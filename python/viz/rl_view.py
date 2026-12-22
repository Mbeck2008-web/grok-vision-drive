"""Dedicated RL View visualizer: model mistakes (`rejected`) vs hindsight ideal (`chosen`).

Pure OpenCV + NumPy, torch-free, zero VRAM, default OFF (`RLViewConfig.enabled=False`),
zero safety-path imports.

Layout (deterministic BGR uint8 composite):
- Left panel: Forward camera view with 3D ground-projected 10 s trajectory ribbons
  (`rejected` in amber-red, `chosen` in emerald/ice-blue) + legend pill.
- Right panel: BEV top-down view (+Y forward up, +X lateral right) with metric grid,
  range rings, ego footprint, optional traffic boxes, both 10 s trajectories, 2s/5s/10s
  time ticks, and max lateral divergence callout.
- Bottom HUD strip: Color-coded mistake tag badge + severity + speed/timestamp +
  `(a_lat, a_lon)` actual vs ideal & delta table + optional DPO margin / reward strip.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from python.train.plan_labels import PLAN_HORIZON_S, PLAN_STEPS, PLAN_T_IDXS

VALID_SEVERITIES: tuple[str, ...] = ("good", "non_ideal", "bad")


def _finite_xy_or_none(x: Any, y: Any) -> tuple[float, float] | None:
    try:
        fx_, fy_ = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx_) and math.isfinite(fy_)):
        return None
    return fx_, fy_


def _xy_or_none(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        if value.get("x") is None or value.get("y") is None:
            return None
        return _finite_xy_or_none(value["x"], value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None:
        return _finite_xy_or_none(value[0], value[1])
    return None


def _world_to_ego(
    world_xy: Sequence[float],
    ego_pos: Any,
    ego_dir: Any,
) -> tuple[float, float] | None:
    """Vehicle frame (x right, y forward); same math as signal_labels.world_to_ego.

    Inlined so this viz module never imports train-only `python.collect.signal_labels`
    (scripts/test_signal_labels.py isolation rule). Returns None for degenerate/invalid poses.
    """
    # pos / direction non-finite -> None via _xy_or_none (which returns only finite pairs)
    pos = _xy_or_none(ego_pos)
    direction = _xy_or_none(ego_dir)
    if pos is None or direction is None:
        return None
    world = _finite_xy_or_none(world_xy[0], world_xy[1]) if len(world_xy) >= 2 else None
    if world is None:
        return None
    fx, fy = direction
    norm = math.hypot(fx, fy)
    if not math.isfinite(norm):
        return None
    if norm < 1e-6:
        return None
    fx, fy = fx / norm, fy / norm
    rx, ry = fy, -fx
    dx, dy = world[0] - pos[0], world[1] - pos[1]
    return dx * rx + dy * ry, dx * fx + dy * fy

# Palette (BGR)
_COL_BG_DARK = (20, 22, 26)
_COL_BEV_BG = (18, 22, 28)
_COL_HUD_BG = (16, 18, 22)
_COL_BORDER = (52, 58, 68)
_COL_GRID = (38, 44, 54)
_COL_TEXT = (238, 242, 246)
_COL_MUTED = (155, 165, 178)

# Rejected (actual model action): amber-red
_COL_REJ_FILL = (40, 72, 235)
_COL_REJ_LINE = (55, 140, 255)
_COL_REJ_CORE = (60, 85, 255)

# Chosen (hindsight ideal): emerald / ice-blue
_COL_CHO_FILL = (190, 220, 70)
_COL_CHO_LINE = (165, 245, 120)
_COL_CHO_CORE = (245, 225, 95)

# Severity badge colors (BGR)
_SEVERITY_BG: dict[str, tuple[int, int, int]] = {
    "good": (65, 150, 65),
    "non_ideal": (35, 150, 230),
    "bad": (45, 50, 215),
}


class RLViewError(ValueError):
    """Raised on invalid RL View inputs, calibration, or configuration."""


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise RLViewError(f"{name} must be a finite float, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise RLViewError(f"{name} must be finite, got {val!r}")
    return out


def _require_pos_int(val: Any, name: str, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise RLViewError(f"{name} must be an int >= {minimum}, got {val!r}")
    out = int(val)
    if out < minimum:
        raise RLViewError(f"{name} must be >= {minimum}, got {out}")
    return out


@dataclass(frozen=True)
class RLCameraCalib:
    """Pinhole forward camera intrinsics + ego-frame mount pose (+X right, +Y fwd, +Z up)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pos_m: tuple[float, float, float] = (0.0, 0.3, 1.45)
    pitch_deg: float = -3.0
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        _require_pos_int(self.width, "width", 1)
        _require_pos_int(self.height, "height", 1)
        if _require_finite_float(self.fx, "fx") <= 0.0:
            raise RLViewError(f"fx must be > 0, got {self.fx}")
        if _require_finite_float(self.fy, "fy") <= 0.0:
            raise RLViewError(f"fy must be > 0, got {self.fy}")
        _require_finite_float(self.cx, "cx")
        _require_finite_float(self.cy, "cy")
        if len(self.pos_m) != 3:
            raise RLViewError(f"pos_m must have length 3, got {len(self.pos_m)}")
        for i, v in enumerate(self.pos_m):
            _require_finite_float(v, f"pos_m[{i}]")
        _require_finite_float(self.pitch_deg, "pitch_deg")
        _require_finite_float(self.yaw_deg, "yaw_deg")


@dataclass(frozen=True)
class RLActionPair:
    """Lookahead lateral/longitudinal acceleration pair (m/s^2) for rejected vs chosen."""

    rejected_a_lat: float
    rejected_a_lon: float
    chosen_a_lat: float
    chosen_a_lon: float

    def __post_init__(self) -> None:
        _require_finite_float(self.rejected_a_lat, "rejected_a_lat")
        _require_finite_float(self.rejected_a_lon, "rejected_a_lon")
        _require_finite_float(self.chosen_a_lat, "chosen_a_lat")
        _require_finite_float(self.chosen_a_lon, "chosen_a_lon")

    @property
    def delta_a_lat(self) -> float:
        return float(self.chosen_a_lat) - float(self.rejected_a_lat)

    @property
    def delta_a_lon(self) -> float:
        return float(self.chosen_a_lon) - float(self.rejected_a_lon)


@dataclass(frozen=True)
class RLMarginInfo:
    """Optional DPO margin / implicit reward telemetry for the HUD strip."""

    dpo_margin: float
    chosen_reward: float
    rejected_reward: float
    step: int | None = None

    def __post_init__(self) -> None:
        _require_finite_float(self.dpo_margin, "dpo_margin")
        _require_finite_float(self.chosen_reward, "chosen_reward")
        _require_finite_float(self.rejected_reward, "rejected_reward")
        if self.step is not None:
            _require_pos_int(self.step, "step", 0)


@dataclass(frozen=True)
class RLTrafficBox:
    """Nearby traffic object in ego BEV coordinates (+X right, +Y forward).

    `yaw_rad` is the box heading relative to ego +Y, CCW positive (left turn > 0,
    matching `python/train/plan_labels.py`). The BEV panel draws the rotated footprint and,
    when non-empty, `label`.
    """

    x_m: float
    y_m: float
    length_m: float = 4.5
    width_m: float = 1.9
    yaw_rad: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        _require_finite_float(self.x_m, "x_m")
        _require_finite_float(self.y_m, "y_m")
        if _require_finite_float(self.length_m, "length_m") <= 0.0:
            raise RLViewError("length_m must be > 0")
        if _require_finite_float(self.width_m, "width_m") <= 0.0:
            raise RLViewError("width_m must be > 0")
        _require_finite_float(self.yaw_rad, "yaw_rad")


@dataclass(frozen=True)
class RLViewConfig:
    """Configuration for RL View rendering. Defaults to OFF (`enabled=False`)."""

    enabled: bool = False
    cam_width: int = 768
    cam_height: int = 432
    bev_width: int = 352
    hud_height: int = 108
    bev_max_forward_m: float = 80.0
    bev_half_lat_m: float = 20.0
    ribbon_half_width_m: float = 0.85
    ribbon_alpha: float = 0.34
    horizon_s: float = PLAN_HORIZON_S

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise RLViewError(f"enabled must be bool, got {self.enabled!r}")
        _require_pos_int(self.cam_width, "cam_width", 160)
        _require_pos_int(self.cam_height, "cam_height", 120)
        _require_pos_int(self.bev_width, "bev_width", 160)
        _require_pos_int(self.hud_height, "hud_height", 72)
        if _require_finite_float(self.bev_max_forward_m, "bev_max_forward_m") <= 5.0:
            raise RLViewError("bev_max_forward_m must be > 5.0")
        if _require_finite_float(self.bev_half_lat_m, "bev_half_lat_m") <= 2.0:
            raise RLViewError("bev_half_lat_m must be > 2.0")
        if _require_finite_float(self.ribbon_half_width_m, "ribbon_half_width_m") <= 0.0:
            raise RLViewError("ribbon_half_width_m must be > 0")
        a = _require_finite_float(self.ribbon_alpha, "ribbon_alpha")
        if not (0.0 <= a <= 1.0):
            raise RLViewError(f"ribbon_alpha must be in [0, 1], got {a}")
        if _require_finite_float(self.horizon_s, "horizon_s") <= 0.0:
            raise RLViewError("horizon_s must be > 0")


def _validate_traj(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] not in (2, 4):
        raise RLViewError(f"{name} must have shape (N>=2, 2|4), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise RLViewError(f"{name} contains non-finite values")
    return a


@dataclass(frozen=True)
class RLViewSample:
    """Single-frame RL View payload: chosen vs rejected 10 s trajectories + telemetry."""

    chosen_traj: np.ndarray
    rejected_traj: np.ndarray
    mistake_tag: str
    severity: str
    action_pair: RLActionPair
    camera: RLCameraCalib
    ego_speed_mps: float = 0.0
    frame_idx: int = 0
    timestamp_s: float = 0.0
    clip_id: str = ""
    margin_info: RLMarginInfo | None = None
    traffic: tuple[RLTrafficBox, ...] = ()

    def __post_init__(self) -> None:
        _validate_traj(self.chosen_traj, "chosen_traj")
        _validate_traj(self.rejected_traj, "rejected_traj")
        if not isinstance(self.mistake_tag, str) or not self.mistake_tag.strip():
            raise RLViewError(f"mistake_tag must be a non-empty string, got {self.mistake_tag!r}")
        if self.severity not in VALID_SEVERITIES:
            raise RLViewError(f"severity must be one of {VALID_SEVERITIES}, got {self.severity!r}")
        if not isinstance(self.action_pair, RLActionPair):
            raise RLViewError("action_pair must be an RLActionPair")
        if not isinstance(self.camera, RLCameraCalib):
            raise RLViewError("camera must be an RLCameraCalib")
        _require_finite_float(self.ego_speed_mps, "ego_speed_mps")
        _require_pos_int(self.frame_idx, "frame_idx", 0)
        _require_finite_float(self.timestamp_s, "timestamp_s")
        if self.margin_info is not None and not isinstance(self.margin_info, RLMarginInfo):
            raise RLViewError("margin_info must be RLMarginInfo or None")


def max_lateral_divergence_m(chosen_traj: np.ndarray, rejected_traj: np.ndarray) -> float:
    """Compute max |x_chosen - x_rejected| (meters) over matching step indices."""
    c = _validate_traj(chosen_traj, "chosen_traj")
    r = _validate_traj(rejected_traj, "rejected_traj")
    n = min(c.shape[0], r.shape[0])
    return float(np.max(np.abs(c[:n, 0] - r[:n, 0])))


def _camera_basis(calib: RLCameraCalib) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera (right, up, fwd) unit vectors in GVD ego frame (+X right, +Y fwd, +Z up)."""
    yaw = math.radians(calib.yaw_deg)
    pitch = math.radians(calib.pitch_deg)
    # Same convention as python/sensors/cameras.py:yaw_pitch_to_dir_up and cameras.json:
    # yaw CW around +Z (right positive, +78 deg = pillarR), pitch up positive.
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = np.array([sy * cp, cy * cp, sp], dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-9:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    return right, up, fwd


def project_ego_xy_to_image(
    xy: np.ndarray,
    calib: RLCameraCalib,
    *,
    z_m: float = 0.0,
    min_depth_m: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ego ground points (N, 2) -> (uv (N, 2) float64, valid (N,) bool)."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise RLViewError(f"xy must have shape (N, >=2), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=bool)
    if not np.all(np.isfinite(pts[:, :2])):
        raise RLViewError("xy contains non-finite values")

    right, up, fwd = _camera_basis(calib)
    cam_pos = np.asarray(calib.pos_m, dtype=np.float64)
    p3 = np.empty((pts.shape[0], 3), dtype=np.float64)
    p3[:, 0] = pts[:, 0]
    p3[:, 1] = pts[:, 1]
    p3[:, 2] = float(z_m)
    rel = p3 - cam_pos[None, :]

    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd

    valid = np.isfinite(zc) & (zc >= float(min_depth_m))
    uv = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(valid):
        inv_z = 1.0 / zc[valid]
        uv[valid, 0] = calib.cx + calib.fx * (xc[valid] * inv_z)
        uv[valid, 1] = calib.cy - calib.fy * (yc[valid] * inv_z)
    return uv, valid


def ego_xy_to_bev_px(
    x_m: float,
    y_m: float,
    *,
    bev_w: int,
    bev_h: int,
    max_forward_m: float = 80.0,
    half_lat_m: float = 20.0,
    ego_bottom_margin_px: int = 36,
) -> tuple[int, int]:
    """Map ego (x_m right, y_m forward) to BEV pixel coordinates (+Y up, +X right)."""
    px = int(round((bev_w * 0.5) + (float(x_m) / float(half_lat_m)) * (bev_w * 0.5)))
    usable_h = max(bev_h - ego_bottom_margin_px - 16, 1)
    py = int(round((bev_h - ego_bottom_margin_px) - (float(y_m) / float(max_forward_m)) * usable_h))
    return px, py


def _scale_calib(calib: RLCameraCalib, dst_w: int, dst_h: int) -> RLCameraCalib:
    sx = float(dst_w) / float(calib.width)
    sy = float(dst_h) / float(calib.height)
    return RLCameraCalib(
        width=dst_w,
        height=dst_h,
        fx=calib.fx * sx,
        fy=calib.fy * sy,
        cx=calib.cx * sx,
        cy=calib.cy * sy,
        pos_m=calib.pos_m,
        pitch_deg=calib.pitch_deg,
        yaw_deg=calib.yaw_deg,
    )


def _ribbon_edges_ego(traj: np.ndarray, half_width_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute left and right ribbon edge curves in ego (x, y) coordinates."""
    xy = traj[:, :2]
    d = np.gradient(xy, axis=0)
    norms = np.hypot(d[:, 0], d[:, 1])
    norms = np.where(norms < 1e-6, 1.0, norms)
    # Tangent (tx, ty) -> right normal is (ty, -tx)
    nx = d[:, 1] / norms
    ny = -d[:, 0] / norms
    right_edge = np.stack([xy[:, 0] + nx * half_width_m, xy[:, 1] + ny * half_width_m], axis=1)
    left_edge = np.stack([xy[:, 0] - nx * half_width_m, xy[:, 1] - ny * half_width_m], axis=1)
    return left_edge, right_edge


def _draw_camera_ribbon(
    canvas: np.ndarray,
    traj: np.ndarray,
    calib: RLCameraCalib,
    *,
    fill_bgr: tuple[int, int, int],
    line_bgr: tuple[int, int, int],
    half_width_m: float,
    alpha: float,
) -> None:
    h, w = canvas.shape[:2]
    left_xy, right_xy = _ribbon_edges_ego(traj, half_width_m)
    uv_l, val_l = project_ego_xy_to_image(left_xy, calib, min_depth_m=1.2)
    uv_r, val_r = project_ego_xy_to_image(right_xy, calib, min_depth_m=1.2)
    uv_c, val_c = project_ego_xy_to_image(traj[:, :2], calib, min_depth_m=1.2)

    both = val_l & val_r
    idxs = np.flatnonzero(both)
    if idxs.size >= 2:
        pts_l = np.clip(uv_l[idxs], [-w, -h], [2 * w, 2 * h]).astype(np.int32)
        pts_r = np.clip(uv_r[idxs], [-w, -h], [2 * w, 2 * h]).astype(np.int32)
        poly = np.vstack([pts_l, pts_r[::-1]])
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], fill_bgr, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
        cv2.polylines(canvas, [pts_l], False, line_bgr, 2, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_r], False, line_bgr, 2, lineType=cv2.LINE_AA)

    c_idx = np.flatnonzero(val_c)
    if c_idx.size >= 2:
        pts_c = np.clip(uv_c[c_idx], [-w, -h], [2 * w, 2 * h]).astype(np.int32)
        cv2.polylines(canvas, [pts_c], False, line_bgr, 2, lineType=cv2.LINE_AA)
        # Draw 2s, 5s, 10s milestone dots if trajectory matches PLAN_STEPS
        if traj.shape[0] == PLAN_STEPS:
            for target_t in (2.0, 5.0, 10.0):
                k = int(np.argmin(np.abs(np.asarray(PLAN_T_IDXS) - target_t)))
                if val_c[k]:
                    px, py = int(round(uv_c[k, 0])), int(round(uv_c[k, 1]))
                    if 0 <= px < w and 0 <= py < h:
                        cv2.circle(canvas, (px, py), 4, line_bgr, -1, lineType=cv2.LINE_AA)
                        cv2.circle(canvas, (px, py), 5, (15, 15, 15), 1, lineType=cv2.LINE_AA)


def _draw_camera_panel(frame_bgr: np.ndarray, sample: RLViewSample, cfg: RLViewConfig) -> np.ndarray:
    cam = cv2.resize(frame_bgr, (cfg.cam_width, cfg.cam_height), interpolation=cv2.INTER_AREA)
    calib = _scale_calib(sample.camera, cfg.cam_width, cfg.cam_height)

    # Draw rejected first (underneath), then chosen on top so ideal path stays crystal clear
    _draw_camera_ribbon(
        cam,
        sample.rejected_traj,
        calib,
        fill_bgr=_COL_REJ_FILL,
        line_bgr=_COL_REJ_LINE,
        half_width_m=cfg.ribbon_half_width_m,
        alpha=cfg.ribbon_alpha,
    )
    _draw_camera_ribbon(
        cam,
        sample.chosen_traj,
        calib,
        fill_bgr=_COL_CHO_FILL,
        line_bgr=_COL_CHO_LINE,
        half_width_m=cfg.ribbon_half_width_m,
        alpha=cfg.ribbon_alpha,
    )

    # Top-left translucent legend pill
    pill = cam.copy()
    cv2.rectangle(pill, (12, 10), (350, 62), (16, 18, 24), -1)
    cv2.addWeighted(pill, 0.72, cam, 0.28, 0.0, dst=cam)
    cv2.rectangle(cam, (12, 10), (350, 62), _COL_BORDER, 1)

    cv2.line(cam, (24, 27), (52, 27), _COL_CHO_LINE, 3, lineType=cv2.LINE_AA)
    cv2.putText(
        cam,
        "CHOSEN (hindsight ideal 10s)",
        (60, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        _COL_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.line(cam, (24, 48), (52, 48), _COL_REJ_LINE, 3, lineType=cv2.LINE_AA)
    cv2.putText(
        cam,
        "REJECTED (model actual 10s)",
        (60, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        _COL_TEXT,
        1,
        cv2.LINE_AA,
    )

    # Top-right clip/title pill
    title = f"RL VIEW  {sample.clip_id}" if sample.clip_id else "RL VIEW"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    x0 = max(cfg.cam_width - tw - 28, 360)
    pill2 = cam.copy()
    cv2.rectangle(pill2, (x0, 10), (cfg.cam_width - 12, 38), (16, 18, 24), -1)
    cv2.addWeighted(pill2, 0.72, cam, 0.28, 0.0, dst=cam)
    cv2.rectangle(cam, (x0, 10), (cfg.cam_width - 12, 38), _COL_BORDER, 1)
    cv2.putText(
        cam,
        title,
        (x0 + 8, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        _COL_CHO_CORE,
        1,
        cv2.LINE_AA,
    )
    return cam


def _draw_bev_panel(sample: RLViewSample, cfg: RLViewConfig) -> np.ndarray:
    w, h = cfg.bev_width, cfg.cam_height
    bev = np.full((h, w, 3), _COL_BEV_BG, dtype=np.uint8)
    max_fwd = cfg.bev_max_forward_m
    half_lat = cfg.bev_half_lat_m

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        return ego_xy_to_bev_px(x_m, y_m, bev_w=w, bev_h=h, max_forward_m=max_fwd, half_lat_m=half_lat)

    # Lateral grid lines every 5 m
    for lx in range(-int(half_lat), int(half_lat) + 1, 5):
        p0 = to_px(float(lx), 0.0)
        p1 = to_px(float(lx), max_fwd)
        col = (48, 56, 68) if lx == 0 else _COL_GRID
        cv2.line(bev, p0, p1, col, 1, lineType=cv2.LINE_AA)

    # Forward range rings every 20 m (plus 10 m)
    ego_px = to_px(0.0, 0.0)
    px_per_m_x = (w * 0.5) / half_lat
    px_per_m_y = max(h - 36 - 16, 1) / max_fwd
    for r_m in (10, 20, 40, 60, 80):
        if r_m > max_fwd:
            continue
        ax = max(1, int(round(r_m * px_per_m_x)))
        ay = max(1, int(round(r_m * px_per_m_y)))
        cv2.ellipse(bev, ego_px, (ax, ay), 0.0, 180.0, 360.0, _COL_GRID, 1, lineType=cv2.LINE_AA)
        _, ly = to_px(0.0, float(r_m))
        if 18 < ly < h - 40:
            cv2.putText(
                bev,
                f"{r_m}m",
                (8, ly + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                _COL_MUTED,
                1,
                cv2.LINE_AA,
            )

    # Traffic boxes (rotated footprint by yaw_rad, optional label)
    for tb in sample.traffic:
        cx_p, cy_p = to_px(tb.x_m, tb.y_m)
        hw_m = max(0.5 * tb.width_m, 3.0 / max(px_per_m_x, 1e-6))
        hl_m = max(0.5 * tb.length_m, 5.0 / max(px_per_m_y, 1e-6))
        cyaw_b, syaw_b = math.cos(float(tb.yaw_rad)), math.sin(float(tb.yaw_rad))
        # CCW-positive heading: forward = (-sin, cos), left = (-cos, -sin)
        fwd_b = (-syaw_b, cyaw_b)
        left_b = (-cyaw_b, -syaw_b)
        corners = []
        for sf, sl in ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)):
            wx = tb.x_m + sf * hl_m * fwd_b[0] + sl * hw_m * left_b[0]
            wy = tb.y_m + sf * hl_m * fwd_b[1] + sl * hw_m * left_b[1]
            corners.append(to_px(wx, wy))
        poly_tb = np.asarray(corners, dtype=np.int32)
        cv2.fillPoly(bev, [poly_tb], (120, 130, 150), lineType=cv2.LINE_AA)
        cv2.polylines(bev, [poly_tb], True, (195, 205, 220), 1, lineType=cv2.LINE_AA)
        if tb.label:
            top_y = int(poly_tb[:, 1].min())
            cv2.putText(
                bev,
                str(tb.label)[:12],
                (max(2, min(cx_p - 12, w - 60)), max(36, top_y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (215, 222, 232),
                1,
                cv2.LINE_AA,
            )

    # Helper to draw BEV trajectory with time ticks
    def draw_traj(traj: np.ndarray, line_col: tuple[int, int, int], core_col: tuple[int, int, int], thick: int) -> None:
        pts = np.array([to_px(float(p[0]), float(p[1])) for p in traj], dtype=np.int32)
        if pts.shape[0] >= 2:
            cv2.polylines(bev, [pts], False, line_col, thick, lineType=cv2.LINE_AA)
            cv2.polylines(bev, [pts], False, core_col, max(1, thick - 2), lineType=cv2.LINE_AA)
            # End arrow
            cv2.arrowedLine(
                bev,
                tuple(int(v) for v in pts[-2]),
                tuple(int(v) for v in pts[-1]),
                line_col,
                2,
                tipLength=0.35,
                line_type=cv2.LINE_AA,
            )
        if traj.shape[0] == PLAN_STEPS:
            for target_t, lbl in ((2.0, "2s"), (5.0, "5s"), (10.0, "10s")):
                k = int(np.argmin(np.abs(np.asarray(PLAN_T_IDXS) - target_t)))
                px, py = int(pts[k, 0]), int(pts[k, 1])
                if 4 <= px < w - 4 and 18 <= py < h - 8:
                    cv2.circle(bev, (px, py), 4, core_col, -1, lineType=cv2.LINE_AA)
                    cv2.putText(
                        bev,
                        lbl,
                        (min(px + 6, w - 26), py + 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        line_col,
                        1,
                        cv2.LINE_AA,
                    )

    draw_traj(sample.rejected_traj, _COL_REJ_LINE, _COL_REJ_CORE, 4)
    draw_traj(sample.chosen_traj, _COL_CHO_LINE, _COL_CHO_CORE, 4)

    # Ego vehicle footprint at bottom center
    ehw = max(5, int(round(0.95 * px_per_m_x)))
    ehl = max(9, int(round(2.3 * px_per_m_y)))
    cv2.rectangle(bev, (ego_px[0] - ehw, ego_px[1] - ehl), (ego_px[0] + ehw, ego_px[1] + ehl), (235, 225, 190), -1)
    cv2.rectangle(bev, (ego_px[0] - ehw, ego_px[1] - ehl), (ego_px[0] + ehw, ego_px[1] + ehl), (30, 35, 45), 1)

    # BEV header bar
    div_m = max_lateral_divergence_m(sample.chosen_traj, sample.rejected_traj)
    cv2.rectangle(bev, (0, 0), (w, 26), (14, 17, 22), -1)
    cv2.line(bev, (0, 26), (w, 26), _COL_BORDER, 1)
    cv2.putText(
        bev,
        f"BEV 10s  |  max |dx| {div_m:.2f} m",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        _COL_TEXT,
        1,
        cv2.LINE_AA,
    )
    # Left border separating camera & BEV
    cv2.line(bev, (0, 0), (0, h - 1), _COL_BORDER, 1)
    return bev


def _draw_hud_strip(sample: RLViewSample, cfg: RLViewConfig) -> np.ndarray:
    total_w = cfg.cam_width + cfg.bev_width
    h = cfg.hud_height
    hud = np.full((h, total_w, 3), _COL_HUD_BG, dtype=np.uint8)
    cv2.line(hud, (0, 0), (total_w - 1, 0), _COL_BORDER, 1)

    # --- Block 1: Mistake tag badge + ego telemetry (x: 14 .. 340) ---
    badge_bg = _SEVERITY_BG[sample.severity]
    tag_text = f"{sample.severity.upper()}: {sample.mistake_tag}"
    cv2.rectangle(hud, (14, 14), (315, 48), badge_bg, -1)
    cv2.rectangle(hud, (14, 14), (315, 48), (235, 240, 245), 1)
    cv2.putText(
        hud,
        tag_text[:30],
        (24, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    mph = sample.ego_speed_mps * 2.23693629
    div_m = max_lateral_divergence_m(sample.chosen_traj, sample.rejected_traj)
    cv2.putText(
        hud,
        f"frame {sample.frame_idx:05d}  t={sample.timestamp_s:6.2f}s  v={sample.ego_speed_mps:4.1f} m/s ({mph:4.1f} mph)",
        (16, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        _COL_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        hud,
        f"horizon={cfg.horizon_s:.0f}s  max_lat_div={div_m:.2f} m",
        (16, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        _COL_MUTED,
        1,
        cv2.LINE_AA,
    )

    # Divider 1
    x_mid = int(total_w * 0.34)
    cv2.line(hud, (x_mid, 12), (x_mid, h - 12), _COL_BORDER, 1)

    # --- Block 2: (a_lat, a_lon) actual vs ideal & delta ---
    ap = sample.action_pair
    x2 = x_mid + 16
    cv2.putText(hud, "ACTION (m/s^2)", (x2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _COL_MUTED, 1, cv2.LINE_AA)
    cv2.putText(hud, "a_lat", (x2 + 135, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _COL_MUTED, 1, cv2.LINE_AA)
    cv2.putText(hud, "a_lon", (x2 + 225, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _COL_MUTED, 1, cv2.LINE_AA)

    cv2.putText(hud, "REJECTED", (x2, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_REJ_LINE, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.rejected_a_lat:+6.2f}", (x2 + 128, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_TEXT, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.rejected_a_lon:+6.2f}", (x2 + 218, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_TEXT, 1, cv2.LINE_AA)

    cv2.putText(hud, "CHOSEN", (x2, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_CHO_LINE, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.chosen_a_lat:+6.2f}", (x2 + 128, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_TEXT, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.chosen_a_lon:+6.2f}", (x2 + 218, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_TEXT, 1, cv2.LINE_AA)

    cv2.putText(hud, "DELTA", (x2, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_CHO_CORE, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.delta_a_lat:+6.2f}", (x2 + 128, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_CHO_CORE, 1, cv2.LINE_AA)
    cv2.putText(hud, f"{ap.delta_a_lon:+6.2f}", (x2 + 218, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_CHO_CORE, 1, cv2.LINE_AA)

    # Divider 2
    x_right = int(total_w * 0.67)
    cv2.line(hud, (x_right, 12), (x_right, h - 12), _COL_BORDER, 1)

    # --- Block 3: Optional DPO margin / reward strip ---
    x3 = x_right + 16
    bar_w = max(total_w - x3 - 20, 120)
    if sample.margin_info is None:
        cv2.putText(hud, "DPO MARGIN / REWARD", (x3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(hud, "N/A (offline preference trainer inactive)", (x3, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, _COL_MUTED, 1, cv2.LINE_AA)
    else:
        mi = sample.margin_info
        step_txt = f"  step {mi.step}" if mi.step is not None else ""
        cv2.putText(
            hud,
            f"DPO MARGIN: {mi.dpo_margin:+.2f}{step_txt}",
            (x3, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            _COL_CHO_LINE if mi.dpo_margin > 0.0 else _COL_REJ_LINE,
            1,
            cv2.LINE_AA,
        )
        # Signed horizontal margin bar centered at 0, clamped to [-3.0, +3.0]
        by0, by1 = 42, 62
        cv2.rectangle(hud, (x3, by0), (x3 + bar_w, by1), (32, 36, 44), -1)
        mid_x = x3 + bar_w // 2
        frac = max(-1.0, min(1.0, mi.dpo_margin / 3.0))
        fill_end = int(round(mid_x + frac * (bar_w * 0.5)))
        bar_col = (95, 215, 110) if mi.dpo_margin > 0.0 else (55, 75, 235)
        cv2.rectangle(hud, (min(mid_x, fill_end), by0 + 2), (max(mid_x, fill_end), by1 - 2), bar_col, -1)
        cv2.line(hud, (mid_x, by0 - 2), (mid_x, by1 + 2), _COL_TEXT, 1)
        cv2.rectangle(hud, (x3, by0), (x3 + bar_w, by1), _COL_BORDER, 1)

        cv2.putText(
            hud,
            f"r_chosen={mi.chosen_reward:+.2f}   r_rejected={mi.rejected_reward:+.2f}",
            (x3, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            _COL_TEXT,
            1,
            cv2.LINE_AA,
        )
    return hud


def render_rl_view(
    frame_bgr: np.ndarray,
    sample: RLViewSample,
    *,
    config: RLViewConfig | None = None,
) -> np.ndarray:
    """Render the composite RL View BGR uint8 image (cam + BEV + HUD strip)."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise RLViewError(
            f"frame_bgr must be a (H, W, 3) uint8 array, got {type(frame_bgr).__name__} "
            f"{getattr(frame_bgr, 'shape', None)}"
        )
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise RLViewError(f"frame_bgr must be non-empty, got shape {frame_bgr.shape}")
    if frame_bgr.dtype != np.uint8:
        raise RLViewError(f"frame_bgr must be uint8, got {frame_bgr.dtype}")
    if not isinstance(sample, RLViewSample):
        raise RLViewError("sample must be an RLViewSample")

    cfg = config if config is not None else RLViewConfig(enabled=True)
    cam = _draw_camera_panel(frame_bgr, sample, cfg)
    bev = _draw_bev_panel(sample, cfg)
    top = np.hstack([cam, bev])
    hud = _draw_hud_strip(sample, cfg)
    return np.vstack([top, hud])


def render_rl_view_if_enabled(
    frame_bgr: np.ndarray,
    sample: RLViewSample,
    *,
    config: RLViewConfig | None = None,
) -> np.ndarray:
    """Opt-in runtime gate: returns `frame_bgr` by exact identity when `config.enabled` is False."""
    if config is None or not config.enabled:
        return frame_bgr
    return render_rl_view(frame_bgr, sample, config=config)


# ---------------------------------------------------------------------------
# Real BeamNG clip helpers (cameras.json + state.jsonl + raw RGB frames)
# ---------------------------------------------------------------------------


def camera_calib_from_cameras_json(path: str | Path, cam_id: str = "main") -> RLCameraCalib:
    """Load pinhole `RLCameraCalib` for `cam_id` from a BeamNG clip's `cameras.json`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cams = raw.get("cameras", [])
    if not isinstance(cams, list):
        raise RLViewError(f"unexpected cameras.json format in {path}")
    for c in cams:
        if c.get("id") == cam_id:
            w, h = int(c["resolution"][0]), int(c["resolution"][1])
            intr = c["intrinsics"]
            pos = c.get("pos_m", [0.0, 0.3, 1.45])
            return RLCameraCalib(
                width=w,
                height=h,
                fx=float(intr["fx"]),
                fy=float(intr["fy"]),
                cx=float(intr["cx"]),
                cy=float(intr["cy"]),
                pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                pitch_deg=float(c.get("pitch_deg", -3.0)),
                yaw_deg=float(c.get("yaw_deg", 0.0)),
            )
    raise RLViewError(f"camera id {cam_id!r} not found in {path}")


def _estimate_lookahead_action(traj: np.ndarray) -> tuple[float, float]:
    """Estimate (a_lat, a_lon) m/s^2 at ~0.5 s lookahead from a 10 s trajectory."""
    t = np.asarray(PLAN_T_IDXS[: traj.shape[0]], dtype=np.float64)
    k = min(traj.shape[0] - 1, max(2, int(np.argmin(np.abs(t - 0.5)))))
    dt = max(float(t[k]), 0.1)
    # x(dt) ~= 0.5 * a_lat * dt^2 for initial tangent along +Y
    a_lat = float(2.0 * traj[k, 0] / (dt * dt))
    if traj.shape[1] >= 4:
        a_lon = float((traj[k, 3] - traj[0, 3]) / dt)
    else:
        a_lon = 0.0
    return max(-8.0, min(8.0, a_lat)), max(-8.0, min(8.0, a_lon))


def load_beamng_rl_view_sample(
    clip_dir: str | Path,
    *,
    frame_idx: int = 60,
    cam_id: str = "main",
    mistake_tag: str = "lane_drift",
    severity: str = "bad",
    lateral_drift_m: float = 2.0,
    long_overshoot_m: float = 3.0,
    margin_info: RLMarginInfo | None = None,
) -> tuple[np.ndarray, RLViewSample]:
    """Build a real BeamNG `(frame_bgr, RLViewSample)` from `state.jsonl` + `cameras.json` + RGB."""
    root = Path(clip_dir)
    calib = camera_calib_from_cameras_json(root / "cameras.json", cam_id=cam_id)
    rows: list[dict[str, Any]] = []
    with (root / "state.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise RLViewError(f"no rows in {root / 'state.jsonl'}")

    idx = max(0, min(int(frame_idx), len(rows) - 1))
    row0 = rows[idx]
    fi = int(row0.get("i", idx))
    img_path = root / "raw" / cam_id / f"{fi // 1000:03d}" / f"{fi:06d}.jpg"
    if not img_path.exists():
        img_path = root / "raw" / cam_id / f"{fi // 1000:03d}" / f"{fi:06d}.png"
    frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RLViewError(f"could not read RGB frame at {img_path}")

    ego0 = row0["ego"]
    t0 = float(row0.get("t", 0.0))
    speed0 = float(ego0.get("speed_mps", 0.0))
    pos0 = ego0["pos"]
    dir0 = ego0["dir"]

    # Collect future ego positions in frame0 ego coords over [0, 10] s
    fut_t: list[float] = []
    fut_x: list[float] = []
    fut_y: list[float] = []
    fut_spd: list[float] = []
    for r in rows[idx:]:
        dt = float(r.get("t", t0)) - t0
        if dt < -1e-6:
            continue
        ep = r["ego"]["pos"]
        ego_xy = _world_to_ego((ep[0], ep[1], ep[2]), pos0, dir0)
        if ego_xy is None:
            raise RLViewError(
                f"cannot transform future ego pose to ego frame at frame {fi} "
                f"(degenerate or invalid ego pos/dir: pos={pos0!r}, dir={dir0!r})"
            )
        ex, ey = ego_xy[:2]
        fut_t.append(dt)
        fut_x.append(float(ex))
        fut_y.append(float(ey))
        fut_spd.append(float(r["ego"].get("speed_mps", speed0)))
        if dt >= PLAN_HORIZON_S + 0.5:
            break

    t_grid = np.asarray(PLAN_T_IDXS, dtype=np.float64)
    if len(fut_t) >= 2 and fut_t[-1] >= 1.0:
        ft = np.asarray(fut_t, dtype=np.float64)
        cx = np.interp(t_grid, ft, np.asarray(fut_x, dtype=np.float64))
        cy = np.interp(t_grid, ft, np.asarray(fut_y, dtype=np.float64))
        cspd = np.interp(t_grid, ft, np.asarray(fut_spd, dtype=np.float64))
    else:
        cx = np.zeros_like(t_grid)
        cy = max(speed0, 4.0) * t_grid
        cspd = np.full_like(t_grid, max(speed0, 4.0))

    # plan_labels convention: relative heading CCW positive (left turn > 0)
    cyaw = np.arctan2(-np.gradient(cx), np.gradient(cy))
    chosen = np.stack([cx, cy, cyaw, cspd], axis=1)

    # Construct perturbed rejected model trajectory (smooth lateral drift + longitudinal overshoot)
    frac = t_grid / PLAN_HORIZON_S
    rx = cx + float(lateral_drift_m) * (frac**1.3)
    ry = cy + float(long_overshoot_m) * (frac**1.1)
    # Rejected speed = chosen speed + d/dt of the longitudinal offset, so a non-zero
    # long_overshoot_m yields a time-varying speed delta (non-zero delta_a_lon).
    rspd = np.maximum(0.0, cspd + np.gradient(ry - cy, t_grid))
    ryaw = np.arctan2(-np.gradient(rx), np.gradient(ry))
    rejected = np.stack([rx, ry, ryaw, rspd], axis=1)

    # Extract nearby traffic boxes in ego frame
    traffic_boxes: list[RLTrafficBox] = []
    for tr in row0.get("traffic") or []:
        tp = tr.get("pos")
        if tp and len(tp) >= 3:
            tr_xy = _world_to_ego((tp[0], tp[1], tp[2]), pos0, dir0)
            if tr_xy is None:
                raise RLViewError(
                    f"cannot transform traffic pose to ego frame at frame {fi} "
                    f"(degenerate or invalid ego pos/dir: pos={pos0!r}, dir={dir0!r})"
                )
            tx, ty = tr_xy[:2]
            if -30.0 <= tx <= 30.0 and -5.0 <= ty <= 90.0:
                traffic_boxes.append(RLTrafficBox(x_m=float(tx), y_m=float(ty)))

    c_lat, c_lon = _estimate_lookahead_action(chosen)
    r_lat, r_lon = _estimate_lookahead_action(rejected)
    sample = RLViewSample(
        chosen_traj=chosen,
        rejected_traj=rejected,
        mistake_tag=mistake_tag,
        severity=severity,
        action_pair=RLActionPair(
            rejected_a_lat=r_lat,
            rejected_a_lon=r_lon,
            chosen_a_lat=c_lat,
            chosen_a_lon=c_lon,
        ),
        camera=calib,
        ego_speed_mps=speed0,
        frame_idx=fi,
        timestamp_s=max(0.0, t0 - float(rows[0].get("t", t0))),
        clip_id=root.name,
        margin_info=margin_info,
        traffic=tuple(traffic_boxes),
    )
    return frame, sample
