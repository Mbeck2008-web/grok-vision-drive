"""Dedicated RL View UI: 3D road-plane hindsight overlays, 39-label directional badges,
timeline scrubber, artifact loader, and standalone interactive HTTP/HTML viewer.

Self-contained, pure OpenCV + NumPy + Python stdlib:
- Zero torch, beamngpy, or safety-path imports.
- Zero edits to python/viz/rv_far_view.py or live safety/control modules.
- Strict fail-closed validation on non-finite / malformed / adversarial inputs.
- Strict RFC 8259 JSON (allow_nan=False on serialization; NaN/Inf/overflow rejected on parse).
- Loopback-only HTTP binding by default (127.0.0.1) with path-traversal rejection.
"""
from __future__ import annotations

import html
import json
import math
import threading
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Exceptions & Strict Validation Helpers
# ---------------------------------------------------------------------------


class RLViewUIError(ValueError):
    """Raised on invalid RL View UI inputs, calibration, artifacts, or paths."""


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise RLViewUIError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise RLViewUIError(f"{name} must be finite, got {val!r}")
    return out


def _require_pos_float(val: Any, name: str) -> float:
    out = _require_finite_float(val, name)
    if out <= 0.0:
        raise RLViewUIError(f"{name} must be > 0, got {out}")
    return out


def _require_pos_int(val: Any, name: str, minimum: int = 1) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise RLViewUIError(f"{name} must be an int >= {minimum}, got {val!r}")
    out = int(val)
    if out < minimum:
        raise RLViewUIError(f"{name} must be >= {minimum}, got {out}")
    return out


def _check_json_finite(obj: Any, *, depth: int = 0) -> None:
    if depth > 64:
        raise RLViewUIError("JSON nesting depth exceeded limit")
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RLViewUIError(f"Non-finite float in JSON payload: {obj!r}")
        return
    if isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise RLViewUIError(f"Non-finite float in JSON payload: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise RLViewUIError(f"JSON object key must be str, got {type(k).__name__}")
            _check_json_finite(v, depth=depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _check_json_finite(item, depth=depth + 1)


def _reject_json_constant(token: str) -> Any:
    raise RLViewUIError(f"Non-standard JSON constant rejected: {token!r}")


def loads_strict_json(raw: str) -> Any:
    """Parse strict RFC 8259 JSON, rejecting NaN, Infinity, -Infinity, and float overflow."""
    if not isinstance(raw, str):
        raise RLViewUIError(f"JSON input must be str, got {type(raw).__name__}")
    try:
        parsed = json.loads(raw, parse_constant=_reject_json_constant)
    except RLViewUIError:
        raise
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
        raise RLViewUIError(f"Malformed JSON: {exc}") from exc
    _check_json_finite(parsed)
    return parsed


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RLViewUIError(f"Cannot serialize non-finite float: {obj!r}")
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise RLViewUIError(f"Cannot serialize non-finite float: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


def dumps_strict_json(obj: Any) -> str:
    """Serialize to strict JSON with allow_nan=False; raises RLViewUIError on non-finite."""
    clean = _to_jsonable(obj)
    try:
        return json.dumps(clean, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RLViewUIError(f"Strict JSON serialization failed: {exc}") from exc


# ---------------------------------------------------------------------------
# 39-Label Directional Mistake Taxonomy (matches python/rl/label_taxonomy.py)
# ---------------------------------------------------------------------------

SEVERITIES: tuple[str, ...] = ("good", "non_ideal", "bad", "critical")
SEVERITY_RANK: dict[str, int] = {name: i for i, name in enumerate(SEVERITIES)}

CATEGORIES: tuple[str, ...] = (
    "lateral",
    "turning",
    "longitudinal",
    "intersection",
    "stability",
)

_CATEGORY_COLORS: dict[str, tuple[tuple[int, int, int], str]] = {
    "lateral": ((230, 165, 50), "#32a5e6"),
    "turning": ((215, 110, 175), "#af6ed7"),
    "longitudinal": ((55, 160, 240), "#f0a037"),
    "intersection": ((70, 200, 235), "#ebc846"),
    "stability": ((75, 70, 230), "#e6464b"),
}

_SEVERITY_COLORS: dict[str, tuple[tuple[int, int, int], str]] = {
    "good": ((75, 165, 75), "#4ba54b"),
    "non_ideal": ((40, 165, 235), "#eba528"),
    "bad": ((50, 75, 225), "#e14b32"),
    "critical": ((90, 35, 215), "#d7235a"),
}

_DIR_ARROWS: dict[str, str] = {
    "left": "<-",
    "right": "->",
    "none": "--",
}


@dataclass(frozen=True)
class MistakeBadge:
    """Visual + semantic metadata for one of the 39 directional RL mistake labels."""

    name: str
    category: str
    default_severity: str
    direction: str
    hud_short: str
    description: str
    arrow_ascii: str
    category_bgr: tuple[int, int, int]
    category_hex: str
    severity_bgr: tuple[int, int, int]
    severity_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "default_severity": self.default_severity,
            "direction": self.direction,
            "hud_short": self.hud_short,
            "description": self.description,
            "arrow_ascii": self.arrow_ascii,
            "category_hex": self.category_hex,
            "severity_hex": self.severity_hex,
        }


def _make_badge(
    name: str,
    category: str,
    default_severity: str,
    direction: str,
    hud_short: str,
    description: str,
) -> MistakeBadge:
    cat_bgr, cat_hex = _CATEGORY_COLORS[category]
    sev_bgr, sev_hex = _SEVERITY_COLORS[default_severity]
    return MistakeBadge(
        name=name,
        category=category,
        default_severity=default_severity,
        direction=direction,
        hud_short=hud_short,
        description=description,
        arrow_ascii=_DIR_ARROWS[direction],
        category_bgr=cat_bgr,
        category_hex=cat_hex,
        severity_bgr=sev_bgr,
        severity_hex=sev_hex,
    )


_RAW_BADGES: tuple[MistakeBadge, ...] = (
    # Lateral (6)
    _make_badge("lane_drift_left", "lateral", "non_ideal", "left", "DRIFT L", "Ego drifted left of lane center."),
    _make_badge("lane_drift_right", "lateral", "non_ideal", "right", "DRIFT R", "Ego drifted right of lane center."),
    _make_badge("crossed_centerline_left", "lateral", "bad", "left", "X-LINE L", "Ego crossed the left lane boundary/centerline."),
    _make_badge("crossed_shoulder_right", "lateral", "bad", "right", "X-SHLD R", "Ego crossed the right lane boundary/shoulder."),
    _make_badge("off_road_left", "lateral", "critical", "left", "OFFRD L", "Ego left the roadway to the left."),
    _make_badge("off_road_right", "lateral", "critical", "right", "OFFRD R", "Ego left the roadway to the right."),
    # Turning / curvature (9)
    _make_badge("understeer_left", "turning", "bad", "left", "USTR L", "Insufficient yaw response during a left turn."),
    _make_badge("understeer_right", "turning", "bad", "right", "USTR R", "Insufficient yaw response during a right turn."),
    _make_badge("oversteer_left", "turning", "bad", "left", "OSTR L", "Excessive yaw response during a left turn."),
    _make_badge("oversteer_right", "turning", "bad", "right", "OSTR R", "Excessive yaw response during a right turn."),
    _make_badge("cut_corner_left", "turning", "non_ideal", "left", "CUT L", "Ego cut toward the inside of a left turn."),
    _make_badge("cut_corner_right", "turning", "non_ideal", "right", "CUT R", "Ego cut toward the inside of a right turn."),
    _make_badge("wide_turn_left", "turning", "non_ideal", "left", "WIDE L", "Ego tracked wide toward the outside of a left turn."),
    _make_badge("wide_turn_right", "turning", "non_ideal", "right", "WIDE R", "Ego tracked wide toward the outside of a right turn."),
    _make_badge("wrong_turn_direction", "turning", "critical", "none", "WRONG TRN", "Ego steered opposite to the required turn direction."),
    # Longitudinal / lead-car (10)
    _make_badge("stopped_car_overshoot", "longitudinal", "critical", "none", "STOP CAR", "Ego overshot or failed to stop for a stopped lead vehicle."),
    _make_badge("late_braking_lead_car", "longitudinal", "bad", "none", "LATE BRK", "Late braking while closing on a lead vehicle."),
    _make_badge("tailgating_lead_car", "longitudinal", "non_ideal", "none", "TAILGATE", "Following a lead vehicle with unsafe time headway."),
    _make_badge("cut_in_late_yield", "longitudinal", "bad", "none", "CUTIN YLD", "Late yield/braking for a vehicle cutting into ego lane."),
    _make_badge("phantom_brake", "longitudinal", "bad", "none", "PHNT BRK", "Strong braking with no obstacle, signal, or sharp curve."),
    _make_badge("unnecessary_hard_brake", "longitudinal", "non_ideal", "none", "HARD BRK", "Excessively hard braking despite ample stopping margin."),
    _make_badge("harsh_accel", "longitudinal", "non_ideal", "none", "HARSH ACC", "Excessive forward acceleration."),
    _make_badge("speeding_over_limit", "longitudinal", "non_ideal", "none", "SPEEDING", "Ego speed exceeded the posted/target speed limit."),
    _make_badge("too_slow_impeding", "longitudinal", "non_ideal", "none", "TOO SLOW", "Ego drove far below speed limit on clear road."),
    _make_badge("longitudinal_jerk", "longitudinal", "non_ideal", "none", "LON JERK", "Abrupt longitudinal acceleration change (jerk)."),
    # Intersection / signal / route (5)
    _make_badge("stop_sign_overshoot", "intersection", "bad", "none", "STOP OVR", "Ego crossed past a stop-sign line without stopping."),
    _make_badge("stop_sign_rolling", "intersection", "non_ideal", "none", "ROLL STOP", "Ego rolled through a stop sign without a full stop."),
    _make_badge("red_light_violation", "intersection", "critical", "none", "RED LIGHT", "Ego entered an intersection against a red traffic signal."),
    _make_badge("missed_route_turn", "intersection", "bad", "none", "MISS TRN", "Ego missed a required route turn."),
    _make_badge("wrong_lane_for_turn", "intersection", "non_ideal", "none", "WRNG LANE", "Ego approached a required turn from the wrong lane."),
    # Stability / safety (9)
    _make_badge("harsh_steer_left", "stability", "non_ideal", "left", "H-STR L", "Abrupt steering rate to the left."),
    _make_badge("harsh_steer_right", "stability", "non_ideal", "right", "H-STR R", "Abrupt steering rate to the right."),
    _make_badge("steering_oscillation", "stability", "bad", "none", "STR OSC", "Repeated rapid steering reversals."),
    _make_badge("spinout_yaw", "stability", "critical", "none", "SPINOUT", "Extreme yaw rate or slip angle indicating loss of control."),
    _make_badge("collision_front", "stability", "critical", "none", "COLL FRT", "Frontal collision detected."),
    _make_badge("collision_side_left", "stability", "critical", "left", "COLL L", "Left-side collision detected."),
    _make_badge("collision_side_right", "stability", "critical", "right", "COLL R", "Right-side collision detected."),
    _make_badge("collision_rear", "stability", "critical", "none", "COLL REAR", "Rear collision detected."),
    _make_badge("aeb_triggered", "stability", "critical", "none", "AEB", "Automatic emergency braking activated."),
)

MISTAKE_TAXONOMY: dict[str, MistakeBadge] = {b.name: b for b in _RAW_BADGES}
ALL_39_LABELS: tuple[str, ...] = tuple(b.name for b in _RAW_BADGES)


def get_mistake_badge(label: str) -> MistakeBadge:
    """Return the MistakeBadge for one of the 39 directional labels; fail closed if unknown."""
    if not isinstance(label, str) or label not in MISTAKE_TAXONOMY:
        raise RLViewUIError(f"Unknown RL mistake label: {label!r}")
    return MISTAKE_TAXONOMY[label]


def list_taxonomy_badges() -> list[dict[str, Any]]:
    """Return all 39 directional mistake badges as JSON-ready dicts."""
    return [b.to_dict() for b in _RAW_BADGES]


# ---------------------------------------------------------------------------
# Exact 3D Road Ground-Plane Camera Model & Pinhole Projector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera intrinsics + vehicle-to-camera extrinsics.

    Vehicle/ego frame: +X right, +Y forward, +Z up (metres, road at z = road_z_m).
    Camera frame: +x_c right, +y_c down, +z_c forward.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pos_m: tuple[float, float, float]
    R_ego_to_cam: np.ndarray  # (3, 3) float64 orthonormal
    near_m: float = 0.05
    far_m: float = 300.0
    road_z_m: float = 0.0
    source: str = "explicit"

    def __post_init__(self) -> None:
        _require_pos_int(self.width, "width")
        _require_pos_int(self.height, "height")
        _require_pos_float(self.fx, "fx")
        _require_pos_float(self.fy, "fy")
        _require_finite_float(self.cx, "cx")
        _require_finite_float(self.cy, "cy")
        _require_pos_float(self.near_m, "near_m")
        far_v = _require_pos_float(self.far_m, "far_m")
        if far_v <= float(self.near_m):
            raise RLViewUIError(f"far_m ({far_v}) must be > near_m ({self.near_m})")
        _require_finite_float(self.road_z_m, "road_z_m")
        if len(self.pos_m) != 3:
            raise RLViewUIError("pos_m must have length 3")
        for i, v in enumerate(self.pos_m):
            _require_finite_float(v, f"pos_m[{i}]")
        R = np.asarray(self.R_ego_to_cam, dtype=np.float64)
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise RLViewUIError("R_ego_to_cam must be a finite (3, 3) matrix")
        err = float(np.max(np.abs(R @ R.T - np.eye(3))))
        if err > 1e-2:
            raise RLViewUIError(f"R_ego_to_cam is not orthonormal (max err={err:.4g})")
        det = float(np.linalg.det(R))
        if det <= 0.5:
            raise RLViewUIError(f"R_ego_to_cam must be right-handed (det={det:.4g})")


def _parse_vec3(val: Any, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)) or len(val) != 3:
        raise RLViewUIError(f"{name} must be a 3-element sequence")
    out = np.array([_require_finite_float(v, f"{name}[{i}]") for i, v in enumerate(val)], dtype=np.float64)
    return out


def _basis_from_dir_up(direction: Sequence[float], up: Sequence[float]) -> np.ndarray:
    fwd = _parse_vec3(direction, "direction")
    up_v = _parse_vec3(up, "up")
    fn = float(np.linalg.norm(fwd))
    un = float(np.linalg.norm(up_v))
    if fn < 1e-9 or un < 1e-9:
        raise RLViewUIError("direction and up vectors must be non-zero")
    fwd = fwd / fn
    up_v = up_v / un
    right = np.cross(fwd, up_v)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        raise RLViewUIError("direction and up vectors must not be collinear")
    right = right / rn
    up_ortho = np.cross(right, fwd)
    up_ortho = up_ortho / float(np.linalg.norm(up_ortho))
    down = -up_ortho
    return np.vstack([right, down, fwd]).astype(np.float64)


def _basis_from_euler(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y = math.radians(_require_finite_float(yaw_deg, "yaw_deg"))
    p = math.radians(_require_finite_float(pitch_deg, "pitch_deg"))
    r = math.radians(_require_finite_float(roll_deg, "roll_deg"))
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    fwd = np.array([sy * cp, cy * cp, sp], dtype=np.float64)
    right0 = np.array([cy, -sy, 0.0], dtype=np.float64)
    up0 = np.cross(right0, fwd)
    right = cr * right0 + sr * up0
    up = -sr * right0 + cr * up0
    down = -up
    return np.vstack([right, down, fwd]).astype(np.float64)


def camera_model_from_pose(
    width: int = 640,
    height: int = 480,
    *,
    fov_v_deg: float = 34.0,
    pos_m: Sequence[float] = (0.0, 1.2, 1.26),
    yaw_deg: float = 0.0,
    pitch_deg: float = -6.0,
    roll_deg: float = 0.0,
    near_m: float = 0.05,
    far_m: float = 300.0,
    road_z_m: float = 0.0,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    direction: Sequence[float] | None = None,
    up: Sequence[float] | None = None,
    source: str = "explicit",
) -> CameraModel:
    """Build a validated CameraModel from pose/FOV or explicit intrinsics/basis."""
    w = _require_pos_int(width, "width")
    h = _require_pos_int(height, "height")
    fov_v = _require_finite_float(fov_v_deg, "fov_v_deg")
    if not (1.0 <= fov_v < 179.0):
        raise RLViewUIError(f"fov_v_deg must be in [1, 179), got {fov_v}")
    derived_f = (h * 0.5) / math.tan(math.radians(fov_v * 0.5))
    fx_val = derived_f if fx is None else _require_pos_float(fx, "fx")
    fy_val = derived_f if fy is None else _require_pos_float(fy, "fy")
    cx_val = (w * 0.5) if cx is None else _require_finite_float(cx, "cx")
    cy_val = (h * 0.5) if cy is None else _require_finite_float(cy, "cy")
    pos = _parse_vec3(pos_m, "pos_m")
    if direction is not None and up is not None:
        R = _basis_from_dir_up(direction, up)
    else:
        R = _basis_from_euler(yaw_deg, pitch_deg, roll_deg)
    return CameraModel(
        width=w,
        height=h,
        fx=fx_val,
        fy=fy_val,
        cx=cx_val,
        cy=cy_val,
        pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
        R_ego_to_cam=R,
        near_m=_require_pos_float(near_m, "near_m"),
        far_m=_require_pos_float(far_m, "far_m"),
        road_z_m=_require_finite_float(road_z_m, "road_z_m"),
        source=str(source),
    )


def camera_model_from_cameras_json(
    path: str | Path,
    cam_id: str = "main",
    *,
    road_z_m: float = 0.0,
) -> CameraModel:
    """Load exact main-camera intrinsics & extrinsics from a GVD cameras.json file."""
    p = Path(path)
    if not p.is_file():
        raise RLViewUIError(f"cameras.json not found: {p}")
    data = loads_strict_json(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise RLViewUIError("cameras.json root must be a JSON object")

    entry: Mapping[str, Any] | None = None
    cams = data.get("cameras")
    if isinstance(cams, list):
        for c in cams:
            if isinstance(c, Mapping) and c.get("id") == cam_id:
                entry = c
                break
    elif isinstance(cams, Mapping):
        cand = cams.get(cam_id)
        if isinstance(cand, Mapping):
            entry = cand
    elif isinstance(data.get(cam_id), Mapping):
        entry = data[cam_id]

    if entry is None:
        raise RLViewUIError(f"Camera id {cam_id!r} not found in {p}")

    res = entry.get("resolution", [640, 480])
    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise RLViewUIError(f"Invalid resolution in {p}: {res!r}")
    w = _require_pos_int(res[0], "resolution[0]")
    h = _require_pos_int(res[1], "resolution[1]")

    fov_v = entry.get("fov_v", entry.get("fov_v_deg", 34.0))
    pos = entry.get("pos_m", entry.get("pos", (0.0, 1.2, 1.26)))
    near_m = entry.get("near_m", 0.05)
    far_m = entry.get("far_m", 300.0)
    yaw_deg = entry.get("yaw_deg", 0.0)
    pitch_deg = entry.get("pitch_deg", -6.0)
    roll_deg = entry.get("roll_deg", 0.0)
    direction = entry.get("direction")
    up = entry.get("up")

    fx = fy = cx = cy = None
    intr = entry.get("intrinsics")
    if isinstance(intr, Mapping):
        if "fx" in intr and "fy" in intr:
            fx = intr["fx"]
            fy = intr["fy"]
            cx = intr.get("cx")
            cy = intr.get("cy")
        elif "K" in intr:
            K = intr["K"]
            if isinstance(K, list) and len(K) == 3 and all(isinstance(r, list) and len(r) == 3 for r in K):
                fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]

    return camera_model_from_pose(
        width=w,
        height=h,
        fov_v_deg=fov_v,
        pos_m=pos,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        near_m=near_m,
        far_m=far_m,
        road_z_m=road_z_m,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        direction=direction,
        up=up,
        source=str(p),
    )


def horizon_v_px(cam: CameraModel) -> float:
    """Exact image v-coordinate of the horizon vanishing point for a level forward ray (0, 1, 0)."""
    ray_cam = cam.R_ego_to_cam @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if ray_cam[2] <= 1e-9:
        raise RLViewUIError("Camera does not face forward; horizon undefined")
    return float(cam.cy + cam.fy * (ray_cam[1] / ray_cam[2]))


def ego_to_camera(pts_ego: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Transform (N, 3) ego-frame points into camera frame (+x right, +y down, +z forward)."""
    arr = np.asarray(pts_ego, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
        raise RLViewUIError("pts_ego must be a finite (N, 3) array")
    pos = np.asarray(cam.pos_m, dtype=np.float64)
    return (arr - pos) @ cam.R_ego_to_cam.T


def _validate_traj_xy(traj_xy: Sequence[Any], name: str = "traj_xy") -> np.ndarray:
    try:
        arr = np.asarray(traj_xy, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RLViewUIError(f"{name} must be a numeric (N, 2) sequence") from exc
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 2:
        raise RLViewUIError(f"{name} must have shape (N >= 2, 2+), got {arr.shape}")
    xy = arr[:, :2]
    if not np.all(np.isfinite(xy)):
        raise RLViewUIError(f"{name} contains non-finite coordinates")
    return xy


def _cam_to_uv(pts_cam: np.ndarray, cam: CameraModel) -> np.ndarray:
    z = pts_cam[:, 2]
    u = cam.cx + cam.fx * (pts_cam[:, 0] / z)
    v = cam.cy + cam.fy * (pts_cam[:, 1] / z)
    return np.column_stack([u, v])


def _clip_segment_z(
    a: np.ndarray, b: np.ndarray, z_min: float, z_max: float
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Clip 3D camera-space segment [a, b] to z in [z_min, z_max]."""
    p0 = a.copy()
    p1 = b.copy()
    clipped = False
    for bound, keep_ge in ((z_min, True), (z_max, False)):
        z0, z1 = float(p0[2]), float(p1[2])
        in0 = (z0 >= bound) if keep_ge else (z0 <= bound)
        in1 = (z1 >= bound) if keep_ge else (z1 <= bound)
        if not in0 and not in1:
            return None
        if in0 and in1:
            continue
        clipped = True
        dz = z1 - z0
        if abs(dz) < 1e-12:
            return None
        t = (bound - z0) / dz
        inter = p0 + t * (p1 - p0)
        inter[2] = bound
        if not in0:
            p0 = inter
        else:
            p1 = inter
    return p0, p1, clipped


def _clip_polygon_halfspace_z(
    poly: list[np.ndarray], bound: float, *, keep_ge: bool
) -> list[np.ndarray]:
    """Sutherland-Hodgman 3D polygon clip against z >= bound or z <= bound."""
    if not poly:
        return []
    out: list[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        a = poly[(i - 1) % n]
        b = poly[i]
        za, zb = float(a[2]), float(b[2])
        ina = (za >= bound) if keep_ge else (za <= bound)
        inb = (zb >= bound) if keep_ge else (zb <= bound)
        if ina and inb:
            out.append(b)
        elif ina and not inb:
            dz = zb - za
            if abs(dz) > 1e-12:
                t = (bound - za) / dz
                inter = a + t * (b - a)
                inter[2] = bound
                out.append(inter)
        elif not ina and inb:
            dz = zb - za
            if abs(dz) > 1e-12:
                t = (bound - za) / dz
                inter = a + t * (b - a)
                inter[2] = bound
                out.append(inter)
            out.append(b)
    return out


def project_ground_trajectory(
    traj_xy: Sequence[Any],
    cam: CameraModel,
    *,
    road_z_m: float | None = None,
    z_near: float | None = None,
) -> dict[str, Any]:
    """Project an ego-frame ground-plane trajectory (N, 2) onto the camera image.

    Analytically clips behind-camera segments against z_cam >= z_near (and <= far_m)
    before perspective division.
    """
    xy = _validate_traj_xy(traj_xy, "traj_xy")
    rz = cam.road_z_m if road_z_m is None else _require_finite_float(road_z_m, "road_z_m")
    zn = cam.near_m if z_near is None else _require_pos_float(z_near, "z_near")
    if zn >= cam.far_m:
        raise RLViewUIError(f"z_near ({zn}) must be < far_m ({cam.far_m})")

    pts_ego = np.column_stack([xy[:, 0], xy[:, 1], np.full(xy.shape[0], rz, dtype=np.float64)])
    pts_cam = ego_to_camera(pts_ego, cam)

    polylines: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_z: list[float] = []
    cur_run: list[np.ndarray] = []
    clipped_count = 0

    for i in range(len(pts_cam) - 1):
        seg = _clip_segment_z(pts_cam[i], pts_cam[i + 1], zn, cam.far_m)
        if seg is None:
            clipped_count += 1
            if len(cur_run) >= 2:
                run_cam = np.vstack(cur_run)
                run_uv = _cam_to_uv(run_cam, cam)
                polylines.append(run_uv)
                all_uv.append(run_uv)
                all_z.extend(run_cam[:, 2].tolist())
            cur_run = []
            continue
        p0, p1, was_clipped = seg
        if was_clipped:
            clipped_count += 1
        if not cur_run:
            cur_run = [p0, p1]
        else:
            if float(np.linalg.norm(cur_run[-1] - p0)) < 1e-6:
                cur_run.append(p1)
            else:
                if len(cur_run) >= 2:
                    run_cam = np.vstack(cur_run)
                    run_uv = _cam_to_uv(run_cam, cam)
                    polylines.append(run_uv)
                    all_uv.append(run_uv)
                    all_z.extend(run_cam[:, 2].tolist())
                cur_run = [p0, p1]

    if len(cur_run) >= 2:
        run_cam = np.vstack(cur_run)
        run_uv = _cam_to_uv(run_cam, cam)
        polylines.append(run_uv)
        all_uv.append(run_uv)
        all_z.extend(run_cam[:, 2].tolist())

    points_uv = np.vstack(all_uv) if all_uv else np.zeros((0, 2), dtype=np.float64)
    depths_m = np.asarray(all_z, dtype=np.float64)
    return {
        "polylines": polylines,
        "points_uv": points_uv,
        "depths_m": depths_m,
        "clipped_count": clipped_count,
    }


def _compute_xy_normals(xy: np.ndarray) -> np.ndarray:
    """Compute unit rightward normals in ego XY (+X right, +Y forward) for each waypoint."""
    n = xy.shape[0]
    normals = np.zeros((n, 2), dtype=np.float64)
    valid_seg = False
    for i in range(n):
        if i == 0:
            dx, dy = xy[1, 0] - xy[0, 0], xy[1, 1] - xy[0, 1]
        elif i == n - 1:
            dx, dy = xy[-1, 0] - xy[-2, 0], xy[-1, 1] - xy[-2, 1]
        else:
            dx, dy = xy[i + 1, 0] - xy[i - 1, 0], xy[i + 1, 1] - xy[i - 1, 1]
        norm = math.hypot(float(dx), float(dy))
        if norm > 1e-9:
            valid_seg = True
            # Rightward normal of tangent (dx, dy) in (+X right, +Y fwd) is (dy, -dx)
            normals[i, 0] = dy / norm
            normals[i, 1] = -dx / norm
        elif i > 0:
            normals[i] = normals[i - 1]
        else:
            normals[i] = np.array([1.0, 0.0], dtype=np.float64)
    if not valid_seg:
        raise RLViewUIError("Degenerate zero-length trajectory cannot form a ribbon")
    return normals


def build_ribbon_polygon(
    traj_xy: Sequence[Any],
    cam: CameraModel,
    *,
    ribbon_width_m: float = 1.6,
    road_z_m: float | None = None,
    z_near: float | None = None,
) -> dict[str, Any]:
    """Build perspective-accurate 3D road-plane ribbon quads with analytic near-plane clipping."""
    xy = _validate_traj_xy(traj_xy, "traj_xy")
    width_m = _require_pos_float(ribbon_width_m, "ribbon_width_m")
    rz = cam.road_z_m if road_z_m is None else _require_finite_float(road_z_m, "road_z_m")
    zn = cam.near_m if z_near is None else _require_pos_float(z_near, "z_near")
    if zn >= cam.far_m:
        raise RLViewUIError(f"z_near ({zn}) must be < far_m ({cam.far_m})")

    half_w = width_m * 0.5
    normals = _compute_xy_normals(xy)
    left_xy = xy - normals * half_w
    right_xy = xy + normals * half_w

    z_col = np.full(xy.shape[0], rz, dtype=np.float64)
    left_cam = ego_to_camera(np.column_stack([left_xy[:, 0], left_xy[:, 1], z_col]), cam)
    right_cam = ego_to_camera(np.column_stack([right_xy[:, 0], right_xy[:, 1], z_col]), cam)

    quads_uv: list[np.ndarray] = []
    depths_m: list[float] = []
    for i in range(xy.shape[0] - 1):
        quad_3d = [left_cam[i], right_cam[i], right_cam[i + 1], left_cam[i + 1]]
        clipped = _clip_polygon_halfspace_z(quad_3d, zn, keep_ge=True)
        clipped = _clip_polygon_halfspace_z(clipped, cam.far_m, keep_ge=False)
        if len(clipped) >= 3:
            poly_cam = np.vstack(clipped)
            quads_uv.append(_cam_to_uv(poly_cam, cam))
            depths_m.append(float(np.mean(poly_cam[:, 2])))

    left_proj = project_ground_trajectory(left_xy, cam, road_z_m=rz, z_near=zn)
    right_proj = project_ground_trajectory(right_xy, cam, road_z_m=rz, z_near=zn)
    center_proj = project_ground_trajectory(xy, cam, road_z_m=rz, z_near=zn)

    return {
        "quads_uv": quads_uv,
        "left_polylines": left_proj["polylines"],
        "right_polylines": right_proj["polylines"],
        "center_polylines": center_proj["polylines"],
        "depths_m": depths_m,
        "ribbon_width_m": width_m,
    }


def compute_max_lateral_divergence_m(
    actual_xy: Sequence[Any], ideal_xy: Sequence[Any]
) -> float:
    """Compute max lateral |x_actual - x_ideal| across overlapping waypoints."""
    a = _validate_traj_xy(actual_xy, "actual_traj_xy")
    b = _validate_traj_xy(ideal_xy, "ideal_traj_xy")
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return float(np.max(np.abs(a[:n, 0] - b[:n, 0])))


# ---------------------------------------------------------------------------
# RL Run Artifact Loader & Timeline Index
# ---------------------------------------------------------------------------


@dataclass
class RLTimelineFrame:
    """One frame/step entry in the RL View timeline."""

    index: int
    frame_id: str
    timestamp_s: float
    speed_mps: float
    labels: tuple[str, ...]
    severity: str
    actual_traj_xy: list[list[float]]
    ideal_traj_xy: list[list[float]]
    actual_action: dict[str, float] = field(default_factory=dict)
    ideal_action: dict[str, float] = field(default_factory=dict)
    reward_delta: float | None = None
    dpo_margin: float | None = None
    max_lat_div_m: float = 0.0
    image_path: str | None = None
    note: str = ""
    good_label: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "frame_id": self.frame_id,
            "timestamp_s": self.timestamp_s,
            "speed_mps": self.speed_mps,
            "labels": list(self.labels),
            "badges": [get_mistake_badge(lbl).to_dict() for lbl in self.labels],
            "severity": self.severity,
            "severity_hex": _SEVERITY_COLORS[self.severity][1],
            "reward_delta": self.reward_delta,
            "dpo_margin": self.dpo_margin,
            "max_lat_div_m": self.max_lat_div_m,
            "has_mistake": len(self.labels) > 0 or self.severity != "good",
            "note": self.note,
        }


@dataclass
class RLRunArtifacts:
    """Complete loaded RL View session: summary, timeline frames, and camera calibration."""

    run_id: str
    run_summary: dict[str, Any]
    frames: list[RLTimelineFrame]
    camera: CameraModel
    source_dir: str


def _parse_optional_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return _require_finite_float(val, name)


def _parse_action_dict(val: Any) -> dict[str, float]:
    if not isinstance(val, Mapping):
        return {}
    out: dict[str, float] = {}
    for k, v in val.items():
        if v is None:
            continue
        out[str(k)] = _require_finite_float(v, f"action.{k}")
    return out


def _normalize_labels(raw_labels: Any) -> tuple[str, ...]:
    if raw_labels is None:
        return ()
    if isinstance(raw_labels, str):
        raw_labels = [raw_labels] if raw_labels.strip() else []
    if not isinstance(raw_labels, (list, tuple)):
        raise RLViewUIError(f"labels must be a list of strings, got {type(raw_labels).__name__}")
    out: list[str] = []
    for item in raw_labels:
        s = str(item).strip()
        if not s:
            continue
        # Validate against exact 39-label taxonomy
        get_mistake_badge(s)
        if s not in out:
            out.append(s)
    return tuple(out)


def _resolve_severity(raw_sev: Any, labels: tuple[str, ...]) -> str:
    if isinstance(raw_sev, str) and raw_sev in SEVERITY_RANK:
        sev = raw_sev
    else:
        sev = "good"
    worst = sev
    for lbl in labels:
        b_sev = get_mistake_badge(lbl).default_severity
        if SEVERITY_RANK[b_sev] > SEVERITY_RANK[worst]:
            worst = b_sev
    return worst


def _default_straight_traj(speed_mps: float = 10.0) -> list[list[float]]:
    v = max(2.0, min(35.0, float(speed_mps)))
    return [[0.0, round(3.0 + v * t, 3)] for t in (0.2, 0.6, 1.2, 2.0, 3.0)]


def load_run_summary(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    obj = loads_strict_json(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise RLViewUIError(f"run_summary.json must be a JSON object: {p}")
    return obj


def _load_jsonl_or_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json":
        obj = loads_strict_json(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ("events", "mistakes", "entries", "frames", "items"):
                if isinstance(obj.get(key), list):
                    return [x for x in obj[key] if isinstance(x, dict)]
            return [obj]
        raise RLViewUIError(f"Expected JSON list or object in {path}")
    out: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        rec = loads_strict_json(s)
        if not isinstance(rec, dict):
            raise RLViewUIError(f"{path}:{lineno}: expected JSON object")
        out.append(rec)
    return out


def load_mistake_log(path: str | Path) -> list[dict[str, Any]]:
    return _load_jsonl_or_json_list(Path(path))


def load_replay_entries(path: str | Path) -> list[dict[str, Any]]:
    return _load_jsonl_or_json_list(Path(path))


def _record_to_frame(rec: Mapping[str, Any], fallback_idx: int) -> RLTimelineFrame:
    idx_raw = rec.get("frame_idx", rec.get("index", rec.get("step", fallback_idx)))
    idx = _require_pos_int(idx_raw, "frame_idx", minimum=0)
    frame_id = str(rec.get("frame_id", f"{idx:06d}"))
    ts = _require_finite_float(rec.get("timestamp_s", rec.get("t", idx * 0.1)), "timestamp_s")
    spd = _require_finite_float(rec.get("speed_mps", 10.0), "speed_mps")
    raw_lbls = rec.get("labels", rec.get("mistake_labels"))
    if raw_lbls is None and rec.get("label"):
        raw_lbls = [rec["label"]]
    from python.viz.rl_live_tags import GOOD_LABELS

    good_label = rec.get("good_label")
    raw_list = [raw_lbls] if isinstance(raw_lbls, str) else raw_lbls
    if isinstance(raw_list, (list, tuple)) and any(isinstance(v, str) and v.strip() in GOOD_LABELS for v in raw_list):
        good_label = next(v.strip() for v in raw_list if isinstance(v, str) and v.strip() in GOOD_LABELS)
        raw_lbls = [v for v in raw_list if not (isinstance(v, str) and v.strip() in GOOD_LABELS)]
    if good_label is not None and (not isinstance(good_label, str) or good_label not in GOOD_LABELS):
        raise RLViewUIError(f"Unknown RL positive label: {good_label!r}")
    labels = _normalize_labels(raw_lbls)
    severity = _resolve_severity(rec.get("severity"), labels)

    actual_raw = rec.get("actual_traj_xy", rec.get("rejected_traj_xy"))
    ideal_raw = rec.get("ideal_traj_xy", rec.get("chosen_traj_xy"))
    if actual_raw is None:
        actual_xy = _default_straight_traj(spd)
    else:
        actual_xy = _validate_traj_xy(actual_raw, "actual_traj_xy").tolist()
    if ideal_raw is None:
        ideal_xy = [list(pt) for pt in actual_xy]
    else:
        ideal_xy = _validate_traj_xy(ideal_raw, "ideal_traj_xy").tolist()

    actual_action = _parse_action_dict(rec.get("actual_action", rec.get("rejected_action")))
    ideal_action = _parse_action_dict(rec.get("ideal_action", rec.get("chosen_action")))
    reward_delta = _parse_optional_float(rec.get("reward_delta"), "reward_delta")
    dpo_margin = _parse_optional_float(rec.get("dpo_margin"), "dpo_margin")
    div_m = compute_max_lateral_divergence_m(actual_xy, ideal_xy)

    img_path = rec.get("image_path")
    if img_path is not None:
        img_path = str(img_path)

    return RLTimelineFrame(
        index=idx,
        frame_id=frame_id,
        timestamp_s=ts,
        speed_mps=spd,
        labels=labels,
        severity=severity,
        actual_traj_xy=actual_xy,
        ideal_traj_xy=ideal_xy,
        actual_action=actual_action,
        ideal_action=ideal_action,
        reward_delta=reward_delta,
        dpo_margin=dpo_margin,
        max_lat_div_m=round(div_m, 4),
        image_path=img_path,
        note=str(rec.get("note", "")),
        good_label=good_label,
    )


def load_rl_run_artifacts(
    run_dir: str | Path,
    *,
    clip_dir: str | Path | None = None,
    cam_id: str = "main",
) -> RLRunArtifacts:
    """Load run_summary.json, mistake logs, and replay entries from an RL run directory."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise RLViewUIError(f"RL run directory not found: {rdir}")

    summary = load_run_summary(rdir / "run_summary.json")
    run_id = str(summary.get("run_id") or rdir.name)

    # Camera calibration priority: run_dir/cameras.json -> clip_dir/cameras.json -> canonical fallback
    cam: CameraModel | None = None
    for cand in (rdir / "cameras.json", Path(clip_dir) / "cameras.json" if clip_dir else None):
        if cand is not None and cand.is_file():
            cam = camera_model_from_cameras_json(cand, cam_id=cam_id)
            break
    if cam is None:
        cam = camera_model_from_pose(source="default_fallback")

    records: list[dict[str, Any]] = []
    for fname in ("mistakes.jsonl", "mistakes.json", "flagged_events.jsonl", "events.jsonl"):
        p = rdir / fname
        if p.is_file():
            records.extend(load_mistake_log(p))
    for fname in ("replay.jsonl", "replay_entries.jsonl", "hindsight_pairs.jsonl", "dpo_pairs.jsonl"):
        p = rdir / fname
        if p.is_file():
            records.extend(load_replay_entries(p))

    by_idx: dict[int, RLTimelineFrame] = {}
    for pos, rec in enumerate(records):
        frame = _record_to_frame(rec, pos)
        if frame.index in by_idx:
            # Merge labels and keep worse severity / richer hindsight fields
            prev = by_idx[frame.index]
            merged_labels = tuple(dict.fromkeys(prev.labels + frame.labels))
            merged_sev = _resolve_severity(
                frame.severity if SEVERITY_RANK[frame.severity] >= SEVERITY_RANK[prev.severity] else prev.severity,
                merged_labels,
            )
            by_idx[frame.index] = RLTimelineFrame(
                index=frame.index,
                frame_id=frame.frame_id or prev.frame_id,
                timestamp_s=frame.timestamp_s,
                speed_mps=frame.speed_mps,
                labels=merged_labels,
                severity=merged_sev,
                actual_traj_xy=frame.actual_traj_xy,
                ideal_traj_xy=frame.ideal_traj_xy,
                actual_action=frame.actual_action or prev.actual_action,
                ideal_action=frame.ideal_action or prev.ideal_action,
                reward_delta=frame.reward_delta if frame.reward_delta is not None else prev.reward_delta,
                dpo_margin=frame.dpo_margin if frame.dpo_margin is not None else prev.dpo_margin,
                max_lat_div_m=max(prev.max_lat_div_m, frame.max_lat_div_m),
                image_path=frame.image_path or prev.image_path,
                note=frame.note or prev.note,
                good_label=frame.good_label or prev.good_label,
            )
        else:
            by_idx[frame.index] = frame

    frames = [by_idx[k] for k in sorted(by_idx)]
    # Re-index sequentially for clean 0..N-1 timeline scrubber indexing
    for seq_i, fr in enumerate(frames):
        fr.index = seq_i

    return RLRunArtifacts(
        run_id=run_id,
        run_summary=summary,
        frames=frames,
        camera=cam,
        source_dir=str(rdir),
    )


def _world_to_ego_xy(
    world_xy: Sequence[float], ego_pos: Sequence[float], ego_dir: Sequence[float]
) -> tuple[float, float] | None:
    fx, fy = float(ego_dir[0]), float(ego_dir[1])
    norm = math.hypot(fx, fy)
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    fx, fy = fx / norm, fy / norm
    rx, ry = fy, -fx
    dx = float(world_xy[0]) - float(ego_pos[0])
    dy = float(world_xy[1]) - float(ego_pos[1])
    return dx * rx + dy * ry, dx * fx + dy * fy


def build_demo_artifacts_from_clip(
    clip_dir: str | Path,
    *,
    cam_id: str = "main",
    max_frames: int = 24,
) -> RLRunArtifacts:
    """Build real-clip RL View artifacts from a BeamNG clip's state.jsonl, cameras.json & PNGs."""
    cdir = Path(clip_dir)
    if not cdir.is_dir():
        raise RLViewUIError(f"Clip directory not found: {cdir}")
    cam = camera_model_from_cameras_json(cdir / "cameras.json", cam_id=cam_id)
    pngs = sorted((cdir / "raw" / cam_id).rglob("*.png"))
    if not pngs:
        raise RLViewUIError(f"No PNG frames found under {cdir / 'raw' / cam_id}")

    states: list[dict[str, Any]] = []
    state_path = cdir / "state.jsonl"
    if state_path.is_file():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                states.append(json.loads(s))

    n_total = min(len(pngs), len(states)) if states else len(pngs)
    step = max(1, n_total // max(1, int(max_frames)))
    sample_indices = list(range(0, n_total, step))[:max_frames]

    # Representative 39-label scenarios for visual inspection & offline demo
    demo_scenarios: list[tuple[tuple[str, ...], str, float, float, float, str]] = [
        ((), "good", 0.0, 0.0, 0.0, "Nominal lane centering"),
        (("lane_drift_left", "harsh_steer_right"), "bad", -1.15, 0.0, 0.62, "Drifted left; hindsight stays centered"),
        (("cut_in_late_yield", "late_braking_lead_car"), "bad", 0.45, -0.35, 0.91, "Late yield on cut-in; hindsight brakes earlier"),
        (("crossed_shoulder_right",), "bad", 1.35, 0.0, 0.78, "Right shoulder excursion vs ideal lane center"),
        (("wide_turn_left", "understeer_left"), "bad", 1.05, -0.15, 0.84, "Wide left-turn arc vs tight hindsight apex"),
        (("tailgating_lead_car", "unnecessary_hard_brake"), "non_ideal", -0.35, -0.25, 0.41, "Short headway followed by hard brake"),
    ]

    frames: list[RLTimelineFrame] = []
    mistake_counts: dict[str, int] = {}
    for out_i, src_i in enumerate(sample_indices):
        st = states[src_i] if src_i < len(states) else {}
        ego = st.get("ego", {}) if isinstance(st, dict) else {}
        spd = float(ego.get("speed_mps", 10.0) or 10.0)
        ts = float(st.get("t", src_i * 0.1) or 0.0)
        if states:
            ts = ts - float(states[0].get("t", 0.0) or 0.0)

        # Build true future ego-frame trajectory from future state.jsonl poses
        ideal_pts: list[list[float]] = []
        pos0 = ego.get("pos")
        dir0 = ego.get("dir")
        if pos0 and dir0:
            for k in range(src_i + 2, min(len(states), src_i + 55), 3):
                pk = states[k].get("ego", {}).get("pos")
                if not pk:
                    continue
                xy = _world_to_ego_xy(pk, pos0, dir0)
                if xy is not None and xy[1] >= 2.5 and xy[1] <= 55.0:
                    if not ideal_pts or math.hypot(xy[0] - ideal_pts[-1][0], xy[1] - ideal_pts[-1][1]) >= 1.2:
                        ideal_pts.append([round(xy[0], 3), round(xy[1], 3)])
        if len(ideal_pts) < 4:
            ideal_pts = [[0.0, round(y, 2)] for y in (2.5, 7.0, 13.0, 21.0, 31.0, 43.0)]
        elif ideal_pts[0][1] > 3.5:
            ideal_pts.insert(0, [0.0, 2.5])

        lbls, sev, lat_bias, lon_scale, r_delta, note = demo_scenarios[out_i % len(demo_scenarios)]
        for l in lbls:
            mistake_counts[l] = mistake_counts.get(l, 0) + 1

        actual_pts: list[list[float]] = []
        n_pts = len(ideal_pts)
        for j, (ix, iy) in enumerate(ideal_pts):
            frac = (j + 1) / max(1, n_pts)
            # Smooth progressive lateral & longitudinal deviation flat on the road
            ax = ix + lat_bias * (frac ** 1.35)
            ay = iy * (1.0 - lon_scale * 0.25 * frac)
            actual_pts.append([round(ax, 3), round(max(2.5, ay), 3)])

        div_m = compute_max_lateral_divergence_m(actual_pts, ideal_pts)
        frames.append(
            RLTimelineFrame(
                index=out_i,
                frame_id=f"{src_i:06d}",
                timestamp_s=round(ts, 3),
                speed_mps=round(spd, 2),
                labels=lbls,
                severity=sev,
                actual_traj_xy=actual_pts,
                ideal_traj_xy=ideal_pts,
                actual_action={"a_lat": round(lat_bias * 1.1, 2), "a_lon": round(lon_scale * 3.0, 2)},
                ideal_action={"a_lat": 0.0, "a_lon": round(lon_scale * 6.5, 2)},
                reward_delta=r_delta if lbls else 0.0,
                dpo_margin=round(r_delta * 2.2, 2) if lbls else 0.0,
                max_lat_div_m=round(div_m, 3),
                image_path=str(pngs[src_i]),
                note=note,
                good_label=_clip_good_label(cdir, src_i, st) if not lbls else None,
            )
        )

    summary = {
        "run_id": f"clip_demo_{cdir.name}",
        "clip_dir": str(cdir),
        "episodes": 1,
        "total_steps": len(frames),
        "mistake_counts": mistake_counts,
        "mean_reward_delta": round(
            sum((f.reward_delta or 0.0) for f in frames) / max(1, len(frames)), 3
        ),
    }
    return RLRunArtifacts(
        run_id=summary["run_id"],
        run_summary=summary,
        frames=frames,
        camera=cam,
        source_dir=str(cdir),
    )


def _clip_good_label(cdir: Path, src_i: int, st: Mapping[str, Any]) -> str | None:
    """Derive a display label for a nominal demo frame from that recorded frame's telemetry."""
    from python.rl.label_taxonomy import extract_frame_observation
    from python.viz.rl_live_tags import positive_label

    if not isinstance(st, Mapping) or not st:
        return None
    return positive_label(extract_frame_observation(st)[0])


class RLTimelineIndex:
    """Timeline scrubber index supporting filtering and mistake-to-mistake jumps."""

    def __init__(self, frames: Sequence[RLTimelineFrame]) -> None:
        self._frames: list[RLTimelineFrame] = list(frames)
        self._tags: list[Any] | None = None

    def tag_at(self, idx: int) -> Any:
        if self._tags is None:
            from python.viz.rl_live_tags import timeline_tags

            self._tags = timeline_tags(self._frames)
        return self._tags[idx]

    @property
    def total_frames(self) -> int:
        return len(self._frames)

    def get(self, idx: int) -> RLTimelineFrame:
        if idx < 0 or idx >= len(self._frames):
            raise RLViewUIError(f"Frame index out of range: {idx}")
        return self._frames[idx]

    def filter_frames(
        self,
        *,
        severity: str | None = None,
        category: str | None = None,
        label: str | None = None,
        mistakes_only: bool = False,
    ) -> list[RLTimelineFrame]:
        out: list[RLTimelineFrame] = []
        for fr in self._frames:
            if mistakes_only and not (fr.labels or fr.severity != "good"):
                continue
            if severity and fr.severity != severity:
                continue
            if label and label not in fr.labels:
                continue
            if category:
                if not any(get_mistake_badge(l).category == category for l in fr.labels):
                    continue
            out.append(fr)
        return out

    def next_mistake(self, cur_idx: int) -> int | None:
        for fr in self._frames:
            if fr.index > cur_idx and (fr.labels or fr.severity != "good"):
                return fr.index
        return None

    def prev_mistake(self, cur_idx: int) -> int | None:
        for fr in reversed(self._frames):
            if fr.index < cur_idx and (fr.labels or fr.severity != "good"):
                return fr.index
        return None

    def summary_stats(self) -> dict[str, Any]:
        by_sev = {s: 0 for s in SEVERITIES}
        by_cat = {c: 0 for c in CATEGORIES}
        by_lbl: dict[str, int] = {}
        mistake_frames = 0
        for fr in self._frames:
            by_sev[fr.severity] = by_sev.get(fr.severity, 0) + 1
            if fr.labels or fr.severity != "good":
                mistake_frames += 1
            for l in fr.labels:
                by_lbl[l] = by_lbl.get(l, 0) + 1
                cat = get_mistake_badge(l).category
                by_cat[cat] = by_cat.get(cat, 0) + 1
        return {
            "total_frames": len(self._frames),
            "mistake_frames": mistake_frames,
            "by_severity": by_sev,
            "by_category": by_cat,
            "by_label": by_lbl,
        }


# ---------------------------------------------------------------------------
# OpenCV Frame Overlay Renderer (3D Ground Ribbons + 39-Label HUD + Scrubber)
# ---------------------------------------------------------------------------

_COL_ACTUAL_FILL = (40, 72, 235)   # BGR amber-red
_COL_ACTUAL_EDGE = (55, 145, 255)
_COL_IDEAL_FILL = (180, 225, 65)   # BGR emerald-cyan
_COL_IDEAL_EDGE = (155, 250, 120)
_COL_HUD_BG = (18, 20, 24)
_COL_HUD_BORDER = (62, 68, 80)
_COL_TEXT = (240, 244, 248)
_COL_MUTED = (165, 175, 188)


def _draw_ribbon_overlay(
    canvas: np.ndarray,
    ribbon: Mapping[str, Any],
    fill_bgr: tuple[int, int, int],
    edge_bgr: tuple[int, int, int],
    alpha: float = 0.36,
) -> None:
    quads = ribbon.get("quads_uv", [])
    if not quads:
        return
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    # Draw far-to-near so closer segments sit cleanly on top
    depths = ribbon.get("depths_m", [0.0] * len(quads))
    order = sorted(range(len(quads)), key=lambda i: depths[i], reverse=True)
    for i in order:
        pts = np.asarray(quads[i], dtype=np.float64)
        # Clamp extreme far-offscreen projected vertices safely for cv2.fillPoly
        pts_clamped = np.column_stack([
            np.clip(pts[:, 0], -w * 2.0, w * 3.0),
            np.clip(pts[:, 1], -h * 2.0, h * 3.0),
        ])
        poly_i32 = np.round(pts_clamped).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [poly_i32], fill_bgr, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

    # Crisp perspective edge rails + center dashed markers
    for key, thick in (("left_polylines", 2), ("right_polylines", 2)):
        for pl in ribbon.get(key, []):
            pts = np.asarray(pl, dtype=np.float64)
            if len(pts) < 2:
                continue
            pts_c = np.column_stack([
                np.clip(pts[:, 0], -w * 2.0, w * 3.0),
                np.clip(pts[:, 1], -h * 2.0, h * 3.0),
            ])
            cv2.polylines(
                canvas,
                [np.round(pts_c).astype(np.int32).reshape((-1, 1, 2))],
                isClosed=False,
                color=edge_bgr,
                thickness=thick,
                lineType=cv2.LINE_AA,
            )

    # Perspective cross-rungs at quad boundaries to accentuate flat road-plane grounding
    for i in order:
        pts = np.asarray(quads[i], dtype=np.float64)
        if pts.shape[0] >= 2:
            p0 = (int(round(np.clip(pts[0, 0], -w, w * 2))), int(round(np.clip(pts[0, 1], -h, h * 2))))
            p1 = (int(round(np.clip(pts[1, 0], -w, w * 2))), int(round(np.clip(pts[1, 1], -h, h * 2))))
            cv2.line(canvas, p0, p1, edge_bgr, 1, cv2.LINE_AA)


def _draw_panel_box(
    canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.78
) -> None:
    h, w = canvas.shape[:2]
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    roi = canvas[y0c:y1c, x0c:x1c]
    bg = np.full_like(roi, _COL_HUD_BG)
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    cv2.rectangle(canvas, (x0c, y0c), (x1c - 1, y1c - 1), _COL_HUD_BORDER, 1)


def render_rl_view_frame(
    frame_bgr: np.ndarray,
    item: RLTimelineFrame,
    cam: CameraModel,
    *,
    timeline: RLTimelineIndex | None = None,
    ribbon_width_m: float = 1.6,
    show_overlay: bool = True,
    tag_display: Any = None,
) -> np.ndarray:
    """Render 3D road-plane actual vs ideal ribbons, 39-label badges, and timeline scrubber."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise RLViewUIError("frame_bgr must be a (H, W, 3) uint8 BGR image")
    if frame_bgr.dtype != np.uint8:
        raise RLViewUIError(f"frame_bgr must be uint8, got {frame_bgr.dtype}")
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise RLViewUIError("frame_bgr must be non-empty")

    canvas = frame_bgr.copy()
    if not show_overlay:
        return canvas

    h, w = canvas.shape[:2]
    # Scale camera intrinsics if frame resolution differs from calib resolution
    if w != cam.width or h != cam.height:
        sx = w / float(cam.width)
        sy = h / float(cam.height)
        cam_use = CameraModel(
            width=w,
            height=h,
            fx=cam.fx * sx,
            fy=cam.fy * sy,
            cx=cam.cx * sx,
            cy=cam.cy * sy,
            pos_m=cam.pos_m,
            R_ego_to_cam=cam.R_ego_to_cam,
            near_m=cam.near_m,
            far_m=cam.far_m,
            road_z_m=cam.road_z_m,
            source=cam.source,
        )
    else:
        cam_use = cam

    # 1. Draw ideal hindsight ribbon first, then actual (rejected) ribbon on top
    ideal_rib = build_ribbon_polygon(item.ideal_traj_xy, cam_use, ribbon_width_m=ribbon_width_m)
    actual_rib = build_ribbon_polygon(item.actual_traj_xy, cam_use, ribbon_width_m=ribbon_width_m)
    _draw_ribbon_overlay(canvas, ideal_rib, _COL_IDEAL_FILL, _COL_IDEAL_EDGE, alpha=0.34)
    _draw_ribbon_overlay(canvas, actual_rib, _COL_ACTUAL_FILL, _COL_ACTUAL_EDGE, alpha=0.38)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # 2. Top-left 39-label directional badge HUD
    badges = [get_mistake_badge(lbl) for lbl in item.labels]
    box_h = 34 + max(1, len(badges)) * 22
    box_w = min(w - 16, 330)
    _draw_panel_box(canvas, 8, 8, 8 + box_w, 8 + box_h)

    sev_bgr = _SEVERITY_COLORS[item.severity][0]
    cv2.rectangle(canvas, (14, 14), (92, 32), sev_bgr, -1)
    cv2.putText(canvas, item.severity.upper(), (18, 27), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    meta_txt = f"F#{item.index:03d}  t={item.timestamp_s:.1f}s  v={item.speed_mps:.1f}m/s"
    cv2.putText(canvas, meta_txt, (100, 27), font, 0.42, _COL_TEXT, 1, cv2.LINE_AA)

    if not badges:
        cv2.putText(canvas, "NOMINAL / NO MISTAKE", (16, 52), font, 0.44, (120, 225, 130), 1, cv2.LINE_AA)
    else:
        for bi, b in enumerate(badges[:4]):
            by = 40 + bi * 22
            cv2.rectangle(canvas, (14, by), (18, by + 16), b.category_bgr, -1)
            tag_txt = f"{b.arrow_ascii} {b.hud_short} ({b.name})"
            cv2.putText(canvas, tag_txt[:42], (24, by + 13), font, 0.40, _COL_TEXT, 1, cv2.LINE_AA)

    # 3. Top-right Hindsight / Learning Delta & Legend Card
    rw = min(220, w // 3)
    rx0 = w - rw - 8
    _draw_panel_box(canvas, rx0, 8, w - 8, 102)
    cv2.rectangle(canvas, (rx0 + 8, 16), (rx0 + 20, 26), _COL_ACTUAL_EDGE, -1)
    cv2.putText(canvas, "Actual (model)", (rx0 + 26, 25), font, 0.39, _COL_TEXT, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (rx0 + 8, 32), (rx0 + 20, 42), _COL_IDEAL_EDGE, -1)
    cv2.putText(canvas, "Ideal (hindsight)", (rx0 + 26, 41), font, 0.39, _COL_TEXT, 1, cv2.LINE_AA)

    div_txt = f"Max lat div: {item.max_lat_div_m:.2f} m"
    cv2.putText(canvas, div_txt, (rx0 + 8, 60), font, 0.40, _COL_TEXT, 1, cv2.LINE_AA)
    r_str = "--" if item.reward_delta is None else f"{item.reward_delta:+.2f}"
    m_str = "--" if item.dpo_margin is None else f"{item.dpo_margin:+.2f}"
    cv2.putText(canvas, f"dR:{r_str}  DPO:{m_str}", (rx0 + 8, 78), font, 0.39, _COL_MUTED, 1, cv2.LINE_AA)
    a_lat = item.actual_action.get("a_lat")
    i_lat = item.ideal_action.get("a_lat")
    if a_lat is not None and i_lat is not None:
        cv2.putText(
            canvas, f"a_lat: {a_lat:+.2f} -> {i_lat:+.2f}", (rx0 + 8, 94), font, 0.38, _COL_MUTED, 1, cv2.LINE_AA
        )

    # 4. Bottom Timeline Scrubber Bar
    bar_h = 38
    y0 = h - bar_h - 6
    _draw_panel_box(canvas, 8, y0, w - 8, h - 6)
    track_x0 = 18
    track_x1 = w - 18
    track_y = y0 + 22
    cv2.line(canvas, (track_x0, track_y), (track_x1, track_y), (85, 92, 106), 3, cv2.LINE_AA)

    total = timeline.total_frames if timeline is not None else max(1, item.index + 1)
    if timeline is not None and total > 1:
        for fi in range(total):
            fr = timeline.get(fi)
            if fr.labels or fr.severity != "good":
                fx = int(round(track_x0 + (track_x1 - track_x0) * (fi / float(total - 1))))
                col = _SEVERITY_COLORS[fr.severity][0]
                cv2.line(canvas, (fx, track_y - 7), (fx, track_y + 7), col, 2)

    frac = (item.index / float(total - 1)) if total > 1 else 0.0
    px = int(round(track_x0 + (track_x1 - track_x0) * max(0.0, min(1.0, frac))))
    cv2.circle(canvas, (px, track_y), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, track_y), 4, sev_bgr, -1, cv2.LINE_AA)
    lbl_bar = f"TIMELINE  {item.index + 1}/{total}"
    cv2.putText(canvas, lbl_bar, (track_x0, y0 + 12), font, 0.37, _COL_MUTED, 1, cv2.LINE_AA)
    # Sticky tag: explicit live display, otherwise the recorded timeline up to this frame.
    if tag_display is not None:
        tag_display.render(canvas, inplace=True)
    elif timeline is not None:
        from python.viz.rl_live_tags import StickyTagDisplay

        pos = next((i for i, fr in enumerate(timeline._frames) if fr is item), None)
        if pos is None:
            pos = item.index if 0 <= item.index < timeline.total_frames else None
        if pos is not None:
            tag = timeline.tag_at(pos)
            if tag is not None:
                single = StickyTagDisplay(position="bottom")
                single.update(tag)
                single.render(canvas, inplace=True)
    return canvas


# ---------------------------------------------------------------------------
# Standalone Interactive HTTP/HTML RL View Server
# ---------------------------------------------------------------------------


def validate_safe_subpath(raw_path: str) -> str:
    """Reject path traversal, null bytes, backslashes, and encoded dot-segments."""
    if not isinstance(raw_path, str) or not raw_path:
        raise RLViewUIError("Empty request path")
    if "\x00" in raw_path or "\\" in raw_path:
        raise RLViewUIError("Illegal character in path")
    decoded = urllib.parse.unquote(raw_path)
    if "\x00" in decoded or "\\" in decoded:
        raise RLViewUIError("Illegal encoded character in path")
    parts = decoded.split("/")
    for seg in parts:
        if seg in ("..", "."):
            raise RLViewUIError(f"Path traversal segment rejected: {raw_path!r}")
    return decoded


def build_rl_view_html(run_id: str, *, live_tags: bool = False) -> str:
    """Return a self-contained dark-mode HTML5/JS interactive RL View page."""
    safe_title = html.escape(run_id, quote=True)
    live_js = "true" if live_tags else "false"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GVD RL View - {safe_title}</title>
<style>
  body {{ margin:0; font-family: ui-sans-serif, system-ui, sans-serif; background:#12151a; color:#eef2f6; }}
  header {{ display:flex; justify-content:space-between; align-items:center; padding:10px 16px; background:#1a1f27; border-bottom:1px solid #2b3240; }}
  .wrap {{ display:grid; grid-template-columns: 1fr 340px; gap:14px; padding:14px; max-width:1400px; margin:0 auto; }}
  .card {{ background:#1a1f27; border:1px solid #2b3240; border-radius:8px; padding:12px; }}
  #frameImg {{ width:100%; border-radius:6px; background:#0b0d10; display:block; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-top:10px; }}
  button, select {{ background:#262d3a; color:#eef2f6; border:1px solid #394356; border-radius:6px; padding:6px 10px; cursor:pointer; }}
  button:hover {{ background:#323c4d; }}
  #scrubber {{ width:100%; margin-top:10px; accent-color:#32a5e6; }}
  .ticks {{ position:relative; height:10px; background:#0f1217; border-radius:4px; margin-top:4px; }}
  .tick {{ position:absolute; top:0; width:3px; height:10px; border-radius:1px; }}
  .badge {{ display:inline-block; padding:4px 8px; border-radius:5px; font-size:12px; font-weight:600; margin:3px 4px 3px 0; }}
  .kv {{ display:flex; justify-content:space-between; font-size:13px; padding:4px 0; border-bottom:1px solid #252c38; }}
  .muted {{ color:#9aa6b8; font-size:12px; }}
  .frameWrap {{ position:relative; }}
  #rlTag {{ position:absolute; left:50%; bottom:15%; transform:translateX(-50%); padding:8px 16px;
            border:1px solid #fff; border-radius:6px; color:#fff; font:700 18px ui-monospace, monospace;
            white-space:nowrap; pointer-events:none; }}
  #rlTag[hidden] {{ display:none; }}
  #rlTag.standalone {{ position:static; transform:none; display:block; text-align:center; padding:24px; font-size:26px; }}
</style>
</head>
<body>
<header>
  <div><strong>GVD RL View</strong> <span class="muted">{safe_title}</span></div>
  <div id="runStats" class="muted">Loading...</div>
</header>
<div class="wrap">
  <div class="card">
    <div class="frameWrap">
      <img id="frameImg" alt="RL View Frame" />
      <div id="rlTag" role="status" aria-live="polite" hidden></div>
    </div>
    <input id="scrubber" type="range" min="0" max="0" value="0" />
    <div id="tickBar" class="ticks"></div>
    <div class="controls">
      <button id="btnPrev">Prev</button>
      <button id="btnPlay">Play</button>
      <button id="btnNext">Next</button>
      <button id="btnPrevM">Prev Mistake</button>
      <button id="btnNextM">Next Mistake</button>
      <label><input id="chkOverlay" type="checkbox" checked /> 3D Road Overlay</label>
      <select id="selSeverity">
        <option value="">All Severities</option>
        <option value="critical">Critical</option>
        <option value="bad">Bad</option>
        <option value="non_ideal">Non-Ideal</option>
        <option value="good">Good</option>
      </select>
    </div>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">39-Label Directional Badges</h3>
    <div id="badgeBox" class="muted">None</div>
    <h3>Hindsight vs Actual</h3>
    <div id="deltaBox"></div>
    <h3>Run Summary</h3>
    <div id="summaryBox" class="muted"></div>
  </div>
</div>
<script>
let frames = [];
let curPos = 0;
let timer = null;
const liveTags = {live_js};

let shownTag = null;
let frameRequest = 0;

function showRLTag(tag) {{
  const el = document.getElementById('rlTag');
  if (!tag) {{
    if (liveTags && shownTag !== null) {{
      el.hidden = true;
      shownTag = null;
    }}
    return;
  }}
  if (shownTag !== null && shownTag.event_id === tag.event_id) return;
  shownTag = tag;
  el.textContent = tag.label;
  el.style.background = tag.color_hex;
  el.hidden = false;
}}

async function pollLiveTag() {{
  try {{
    const data = await fetchJson('/api/live-tags');
    showRLTag(data.tag);
  }} catch (e) {{
    // Keep the last tag through a transient request failure.
  }} finally {{
    setTimeout(pollLiveTag, 250);
  }}
}}

async function fetchJson(url) {{
  const r = await fetch(url);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return await r.json();
}}

function makeElement(tag, className, text) {{
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.textContent = String(text);
  return el;
}}

function renderKeyValues(target, rows) {{
  target.replaceChildren();
  rows.forEach(([k, v]) => {{
    const row = makeElement('div', 'kv', '');
    row.appendChild(makeElement('span', '', k));
    row.appendChild(makeElement('strong', '', v));
    target.appendChild(row);
  }});
}}

function renderTicks() {{
  const bar = document.getElementById('tickBar');
  bar.replaceChildren();
  const n = Math.max(1, frames.length - 1);
  frames.forEach((f, i) => {{
    if (f.has_mistake) {{
      const d = document.createElement('div');
      d.className = 'tick';
      d.style.left = ((i / n) * 99) + '%';
      d.style.background = f.severity_hex || '#e14b32';
      bar.appendChild(d);
    }}
  }});
}}

async function showFrame(pos) {{
  if (!frames.length) return;
  curPos = Math.max(0, Math.min(frames.length - 1, pos));
  const fr = frames[curPos];
  const request = ++frameRequest;
  document.getElementById('scrubber').value = curPos;
  const ov = document.getElementById('chkOverlay').checked ? '1' : '0';
  document.getElementById('frameImg').src = '/api/frame/' + fr.index + '/image.png?overlay=' + ov + '&tag=0';
  const detail = await fetchJson('/api/frame/' + fr.index);
  if (!liveTags && request === frameRequest) showRLTag(detail.tag);
  const bbox = document.getElementById('badgeBox');
  bbox.replaceChildren();
  if (!detail.badges.length) {{
    const nominal = makeElement('span', 'badge', 'NOMINAL / GOOD');
    nominal.style.background = '#4ba54b';
    bbox.appendChild(nominal);
  }} else {{
    detail.badges.forEach(b => {{
      const badge = makeElement('div', 'badge', b.arrow_ascii + ' ' + b.hud_short + ' \u00b7 ' + b.name);
      badge.style.background = b.category_hex;
      bbox.appendChild(badge);
      bbox.appendChild(makeElement('div', 'muted', b.description));
    }});
  }}
  renderKeyValues(document.getElementById('deltaBox'), [
    ['Frame', '#' + detail.index + ' (' + detail.frame_id + ')'],
    ['Time / Speed', detail.timestamp_s + 's / ' + detail.speed_mps + ' m/s'],
    ['Max Lat Divergence', detail.max_lat_div_m + ' m'],
    ['Reward Delta', detail.reward_delta === null ? '--' : detail.reward_delta],
    ['DPO Margin', detail.dpo_margin === null ? '--' : detail.dpo_margin],
    ['Note', detail.note || '--'],
  ]);
}}

async function reloadFrames() {{
  const sev = document.getElementById('selSeverity').value;
  const q = sev ? ('?severity=' + encodeURIComponent(sev)) : '';
  const data = await fetchJson('/api/frames' + q);
  frames = data.frames || [];
  const sc = document.getElementById('scrubber');
  sc.max = Math.max(0, frames.length - 1);
  renderTicks();
  if (frames.length) showFrame(0);
}}

async function init() {{
  if (liveTags) pollLiveTag();
  const s = await fetchJson('/api/summary');
  if (liveTags && s.total_frames === 0) {{
    document.getElementById('frameImg').hidden = true;
    document.getElementById('rlTag').classList.add('standalone');
    document.querySelectorAll('#scrubber, #tickBar, .controls').forEach(el => el.hidden = true);
  }}
  document.getElementById('runStats').textContent =
    s.total_frames + ' frames | ' + s.mistake_frames + ' mistakes';
  renderKeyValues(document.getElementById('summaryBox'), [
    ['Run ID', s.run_id],
    ['Mistake Frames', s.mistake_frames + ' / ' + s.total_frames],
  ]);
  await reloadFrames();
}}

document.getElementById('scrubber').addEventListener('input', e => showFrame(parseInt(e.target.value, 10)));
document.getElementById('chkOverlay').addEventListener('change', e => {{
  document.getElementById('rlTag').style.visibility = e.target.checked ? 'visible' : 'hidden';
}});
document.getElementById('btnPrev').addEventListener('click', () => showFrame(curPos - 1));
document.getElementById('btnNext').addEventListener('click', () => showFrame(curPos + 1));
document.getElementById('btnPrevM').addEventListener('click', () => {{
  for (let i = curPos - 1; i >= 0; i--) {{ if (frames[i].has_mistake) {{ showFrame(i); break; }} }}
}});
document.getElementById('btnNextM').addEventListener('click', () => {{
  for (let i = curPos + 1; i < frames.length; i++) {{ if (frames[i].has_mistake) {{ showFrame(i); break; }} }}
}});
document.getElementById('chkOverlay').addEventListener('change', () => showFrame(curPos));
document.getElementById('selSeverity').addEventListener('change', reloadFrames);
document.getElementById('btnPlay').addEventListener('click', () => {{
  if (timer) {{ clearInterval(timer); timer = null; document.getElementById('btnPlay').textContent = 'Play'; return; }}
  document.getElementById('btnPlay').textContent = 'Pause';
  timer = setInterval(() => showFrame((curPos + 1) % Math.max(1, frames.length)), 400);
}});
init();
</script>
</body>
</html>
"""


def _load_or_blank_frame(item: RLTimelineFrame, cam: CameraModel) -> np.ndarray:
    if item.image_path:
        p = Path(item.image_path)
        if p.is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None and img.ndim == 3 and img.shape[2] == 3:
                return img
    # Deterministic synthetic road backdrop if frame image is absent
    bg = np.full((cam.height, cam.width, 3), (32, 36, 42), dtype=np.uint8)
    v_h = int(round(max(0.0, min(float(cam.height - 1), horizon_v_px(cam)))))
    bg[:v_h, :] = (48, 38, 32)
    return bg


class RLViewServer:
    """Standalone loopback-first HTTP server for interactive RL View inspection."""

    def __init__(
        self,
        artifacts: RLRunArtifacts,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        ribbon_width_m: float = 1.6,
        live_tags_path: str | Path | None = None,
    ) -> None:
        from python.viz.rl_live_tags import StickyTagDisplay, TagFileReader

        self.artifacts = artifacts
        self.timeline = RLTimelineIndex(artifacts.frames)
        self.ribbon_width_m = _require_pos_float(ribbon_width_m, "ribbon_width_m")
        self.live_tags = TagFileReader(live_tags_path) if live_tags_path is not None else None
        self.tag_display = StickyTagDisplay(position="bottom")
        self._tag_lock = threading.Lock()
        self._html = build_rl_view_html(artifacts.run_id, live_tags=self.live_tags is not None).encode("utf-8")
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._requested_host = str(host)
        self._requested_port = int(port)

    @property
    def host(self) -> str:
        if self._httpd is None:
            return self._requested_host
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self._requested_port
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _make_handler(self):
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Silent in tests/CLI

            def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: Any) -> None:
                body = dumps_strict_json(payload).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", body)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                try:
                    clean_path = validate_safe_subpath(parsed.path)
                except RLViewUIError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                qs = urllib.parse.parse_qs(parsed.query)

                if clean_path in ("/", "/index.html"):
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", srv._html)
                    return

                if clean_path == "/api/summary":
                    stats = srv.timeline.summary_stats()
                    payload = {
                        "run_id": srv.artifacts.run_id,
                        "run_summary": srv.artifacts.run_summary,
                        **stats,
                    }
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if clean_path == "/api/live-tags":
                    with srv._tag_lock:
                        tag = srv.live_tags.read() if srv.live_tags is not None else None
                    self._send_json(HTTPStatus.OK, {"enabled": srv.live_tags is not None, "tag": tag})
                    return

                if clean_path == "/api/taxonomy":
                    self._send_json(HTTPStatus.OK, {"labels": list_taxonomy_badges()})
                    return

                if clean_path == "/api/frames":
                    sev = qs.get("severity", [None])[0] or None
                    cat = qs.get("category", [None])[0] or None
                    lbl = qs.get("label", [None])[0] or None
                    m_only = qs.get("mistakes_only", ["0"])[0] in ("1", "true", "yes")
                    items = srv.timeline.filter_frames(
                        severity=sev, category=cat, label=lbl, mistakes_only=m_only
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {"frames": [f.to_summary_dict() for f in items]},
                    )
                    return

                if clean_path.startswith("/api/frame/"):
                    rest = clean_path[len("/api/frame/"):]
                    parts = [p for p in rest.split("/") if p]
                    if not parts or not parts[0].isdigit():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid frame index"})
                        return
                    f_idx = int(parts[0])
                    if f_idx < 0 or f_idx >= srv.timeline.total_frames:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Frame not found"})
                        return
                    item = srv.timeline.get(f_idx)
                    if len(parts) == 1:
                        actual_rib = build_ribbon_polygon(
                            item.actual_traj_xy, srv.artifacts.camera, ribbon_width_m=srv.ribbon_width_m
                        )
                        ideal_rib = build_ribbon_polygon(
                            item.ideal_traj_xy, srv.artifacts.camera, ribbon_width_m=srv.ribbon_width_m
                        )
                        detail = {
                            **item.to_summary_dict(),
                            "actual_traj_xy": item.actual_traj_xy,
                            "ideal_traj_xy": item.ideal_traj_xy,
                            "actual_action": item.actual_action,
                            "ideal_action": item.ideal_action,
                            "actual_ribbon": actual_rib,
                            "ideal_ribbon": ideal_rib,
                        }
                        frame_tag = srv.timeline.tag_at(f_idx)
                        detail["tag"] = None if frame_tag is None else frame_tag.to_dict()
                        self._send_json(HTTPStatus.OK, detail)
                        return
                    if len(parts) == 2 and parts[1] == "image.png":
                        show_ov = qs.get("overlay", ["1"])[0] not in ("0", "false", "no")
                        raw = _load_or_blank_frame(item, srv.artifacts.camera)
                        with srv._tag_lock:
                            from python.viz.rl_live_tags import StickyTagDisplay

                            tag = srv.live_tags.read() if srv.live_tags is not None else srv.timeline.tag_at(f_idx)
                            ev = None if tag is None else (tag.event_id if hasattr(tag, "event_id") else tag["event_id"])
                            cur = srv.tag_display.current
                            if ev is None and cur is not None:
                                srv.tag_display = StickyTagDisplay(position="bottom")
                            elif cur is None or cur.event_id != ev:
                                if not srv.tag_display.update(tag):
                                    # Scrubbing back to an earlier recorded event restores that point in the timeline.
                                    srv.tag_display = StickyTagDisplay(position="bottom")
                                    srv.tag_display.update(tag)
                            display_tags = StickyTagDisplay(position="bottom") if qs.get("tag", ["1"])[0] == "0" else srv.tag_display
                            rendered = render_rl_view_frame(
                                raw,
                                item,
                                srv.artifacts.camera,
                                timeline=srv.timeline,
                                ribbon_width_m=srv.ribbon_width_m,
                                show_overlay=show_ov,
                                tag_display=display_tags,
                            )
                        ok, buf = cv2.imencode(".png", rendered)
                        if not ok:
                            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "PNG encode failed"})
                            return
                        self._send_bytes(HTTPStatus.OK, "image/png", buf.tobytes())
                        return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        return _Handler

    def start(self) -> "RLViewServer":
        if self._httpd is not None:
            return self
        self._httpd = ThreadingHTTPServer(
            (self._requested_host, self._requested_port), self._make_handler()
        )
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "RLViewServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
