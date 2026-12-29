"""3D road-plane trajectory & ribbon projector for GVD camera views.

Projects ego-frame 3D/ground-plane trajectory waypoints and road-surface ribbons
into camera pixel coordinates using ``cameras.json`` intrinsics and extrinsics
(mount position, yaw/pitch/roll or ``direction``/``up`` basis, vertical FOV, and
resolution).

Coordinate conventions (matching GVD ``cameras.json`` and ``python/viz/cam_warp.py``):
- Vehicle frame: ``+X`` right, ``+Y`` forward, ``+Z`` up, metres from vehicle origin.
  Default road plane is ``z = 0.0`` (configurable via ``road_z_m`` or 3D waypoints).
- Camera frame: ``+x_c`` right, ``+y_c`` down, ``+z_c`` forward.
- Image pixels: ``u`` right in ``[0, width)``, ``v`` down in ``[0, height)``.

Guarantees:
- Pure NumPy + Python stdlib (zero torch, cv2, or safety-path imports).
- Requires and strictly honors ``plan_mask``: zero-padded tail waypoints are dropped
  and interior masked gaps split into separate runs (no bow-tie lines back to origin).
- Behind-camera points are clipped analytically in 3D camera space against ``z_c = near_m``
  (and ``z_c = far_m``) for both polylines and ribbon quads before perspective division.
- Missing or corrupt calibration uses an explicit, flagged fallback (or raises
  ``CalibrationError`` when ``allow_fallback=False``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Canonical GVD main-camera fallback geometry (matches config/cameras.yaml & real clips).
DEFAULT_MAIN_POS_M: tuple[float, float, float] = (0.0, 1.2, 1.26)
DEFAULT_MAIN_YAW_DEG: float = 0.0
DEFAULT_MAIN_PITCH_DEG: float = -6.0
DEFAULT_MAIN_ROLL_DEG: float = 0.0
DEFAULT_MAIN_FOV_V_DEG: float = 34.0
DEFAULT_MAIN_RESOLUTION: tuple[int, int] = (640, 480)
DEFAULT_NEAR_M: float = 0.05
DEFAULT_FAR_M: float = 300.0
DEFAULT_RIBBON_HALF_WIDTH_M: float = 0.85

_ORTHO_TOL = 1e-2
_ARC_CAP = 1.0e300


def _arg_float(val: Any, name: str) -> float:
    """Validate a non-calibration numeric argument; raises ``ValueError`` (never CalibrationError)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out
_NORM_EPS = 1e-9


class CalibrationError(ValueError):
    """Raised when camera calibration is missing or invalid and fallback is disabled."""


def _strict_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise CalibrationError(f"{name} must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise CalibrationError(f"{name} must be finite, got {val!r}")
    return out


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CalibrationError(f"{name} must be an int, got {type(val).__name__}")
    return int(val)


def _parse_vec3(val: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise CalibrationError(f"{name} must be a 3-element sequence")
    arr = list(val)
    if len(arr) != 3:
        raise CalibrationError(f"{name} must have length 3, got {len(arr)}")
    return (
        _strict_float(arr[0], f"{name}[0]"),
        _strict_float(arr[1], f"{name}[1]"),
        _strict_float(arr[2], f"{name}[2]"),
    )


def _euler_to_basis(
    yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(right, down, forward)`` unit vectors in GVD vehicle frame."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sr, cr = math.sin(roll), math.cos(roll)

    forward = np.array([sy * cp, cy * cp, sp], dtype=np.float64)
    right0 = np.array([cy, -sy, 0.0], dtype=np.float64)
    down0 = np.array([sy * sp, cy * sp, -cp], dtype=np.float64)

    right = right0 * cr + down0 * sr
    down = -right0 * sr + down0 * cr
    return right, down, forward


def _dir_up_to_basis(
    direction: tuple[float, float, float], up: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and validate orthonormal ``(right, down, forward)`` from ``(direction, up)``."""
    d = np.array(direction, dtype=np.float64)
    u = np.array(up, dtype=np.float64)
    # Scale by max-abs first so huge (e.g. 1e200) but valid vectors neither overflow
    # the squared norm nor emit RuntimeWarnings.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        dmax = float(np.max(np.abs(d))) if np.all(np.isfinite(d)) else math.inf
        umax = float(np.max(np.abs(u))) if np.all(np.isfinite(u)) else math.inf
        if not (math.isfinite(dmax) and dmax > 0.0):
            raise CalibrationError("direction vector has zero or non-finite norm")
        if not (math.isfinite(umax) and umax > 0.0):
            raise CalibrationError("up vector has zero or non-finite norm")
        ds = d / dmax
        us = u / umax
        dn = float(np.linalg.norm(ds))
        un = float(np.linalg.norm(us))
        forward = ds / dn
        u_hat = us / un
        dot_du = float(np.dot(forward, u_hat))
    # Original-scale magnitude (may be inf for astronomically large inputs; only
    # used to reject degenerate near-zero vectors).
    dn_scaled = dmax * dn if dmax <= 1.0 else (dn if dmax > _NORM_EPS else dmax * dn)
    un_scaled = umax * un if umax <= 1.0 else (un if umax > _NORM_EPS else umax * un)
    if not (math.isfinite(dn) and dn_scaled > _NORM_EPS):
        raise CalibrationError("direction vector has zero or non-finite norm")
    if not (math.isfinite(un) and un_scaled > _NORM_EPS):
        raise CalibrationError("up vector has zero or non-finite norm")
    if not math.isfinite(dot_du) or abs(dot_du) > _ORTHO_TOL:
        raise CalibrationError(f"direction and up are not orthogonal (dot={dot_du:.4g})")
    right = np.cross(forward, u_hat)
    rn = float(np.linalg.norm(right))
    if not (math.isfinite(rn) and rn > _NORM_EPS):
        raise CalibrationError("direction and up are parallel")
    right = right / rn
    # Exact orthonormal up in the (direction, up) plane, then down = -up_ortho.
    up_ortho = np.cross(right, forward)
    up_ortho = up_ortho / float(np.linalg.norm(up_ortho))
    down = -up_ortho
    return right, down, forward


def _basis_to_euler_deg(
    right: np.ndarray, down: np.ndarray, forward: np.ndarray
) -> tuple[float, float, float]:
    """Recover ``(yaw_deg, pitch_deg, roll_deg)`` from orthonormal ``(right, down, forward)``."""
    fx, fy, fz = float(forward[0]), float(forward[1]), float(forward[2])
    fz_c = max(-1.0, min(1.0, fz))
    pitch_rad = math.asin(fz_c)
    cp = math.cos(pitch_rad)
    if abs(cp) < 1e-7:
        yaw_rad = 0.0
    else:
        yaw_rad = math.atan2(fx, fy)
    sy, cy = math.sin(yaw_rad), math.cos(yaw_rad)
    sp = math.sin(pitch_rad)
    right0 = np.array([cy, -sy, 0.0], dtype=np.float64)
    down0 = np.array([sy * sp, cy * sp, -cp], dtype=np.float64)
    roll_rad = math.atan2(float(np.dot(right, down0)), float(np.dot(right, right0)))
    return math.degrees(yaw_rad), math.degrees(pitch_rad), math.degrees(roll_rad)


def _derive_intrinsics(width: int, height: int, fov_v_deg: float) -> tuple[float, float, float, float]:
    """Derive square-pixel pinhole ``(fx, fy, cx, cy)`` matching GVD ``cameras.json``."""
    half_tan = math.tan(math.radians(fov_v_deg) * 0.5)
    if not math.isfinite(half_tan) or half_tan <= 0.0:
        raise CalibrationError(f"fov_v_deg too small to derive finite focal length, got {fov_v_deg!r}")
    f = (float(height) * 0.5) / half_tan
    if not math.isfinite(f) or f <= 0.0:
        raise CalibrationError(f"derived focal length not finite/positive for fov_v_deg={fov_v_deg!r}")
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    return f, f, cx, cy


@dataclass(frozen=True)
class RoadCameraCalibration:
    """Validated pinhole camera intrinsics & extrinsics in GVD vehicle frame."""

    camera_id: str
    pos_m: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    fov_v_deg: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near_m: float = DEFAULT_NEAR_M
    far_m: float = DEFAULT_FAR_M
    direction: tuple[float, float, float] | None = None
    up: tuple[float, float, float] | None = None
    road_z_m: float = 0.0
    is_fallback: bool = False
    fallback_reason: str | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise CalibrationError("camera_id must be a non-empty string")
        pos = _parse_vec3(self.pos_m, "pos_m")
        object.__setattr__(self, "pos_m", pos)

        yaw = _strict_float(self.yaw_deg, "yaw_deg")
        pitch = _strict_float(self.pitch_deg, "pitch_deg")
        roll = _strict_float(self.roll_deg, "roll_deg")
        fov_v = _strict_float(self.fov_v_deg, "fov_v_deg")
        if not (0.0 < fov_v < 180.0):
            raise CalibrationError(f"fov_v_deg must be in (0, 180), got {fov_v}")
        w = _strict_int(self.width, "width")
        h = _strict_int(self.height, "height")
        if w <= 0 or h <= 0:
            raise CalibrationError(f"resolution must be positive, got {w}x{h}")

        fx = _strict_float(self.fx, "fx")
        fy = _strict_float(self.fy, "fy")
        cx = _strict_float(self.cx, "cx")
        cy = _strict_float(self.cy, "cy")
        if fx <= 0.0 or fy <= 0.0:
            raise CalibrationError(f"focal lengths must be positive, got fx={fx}, fy={fy}")

        near_m = _strict_float(self.near_m, "near_m")
        far_m = _strict_float(self.far_m, "far_m")
        if near_m <= 0.0 or far_m <= near_m:
            raise CalibrationError(f"require 0 < near_m < far_m, got near={near_m}, far={far_m}")

        road_z = _strict_float(self.road_z_m, "road_z_m")
        object.__setattr__(self, "yaw_deg", yaw)
        object.__setattr__(self, "pitch_deg", pitch)
        object.__setattr__(self, "roll_deg", roll)
        object.__setattr__(self, "fov_v_deg", fov_v)
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        object.__setattr__(self, "cx", cx)
        object.__setattr__(self, "cy", cy)
        object.__setattr__(self, "near_m", near_m)
        object.__setattr__(self, "far_m", far_m)
        object.__setattr__(self, "road_z_m", road_z)

        if self.direction is not None and self.up is not None:
            d3 = _parse_vec3(self.direction, "direction")
            u3 = _parse_vec3(self.up, "up")
            right, down, forward = _dir_up_to_basis(d3, u3)
        elif self.direction is not None or self.up is not None:
            raise CalibrationError("direction and up must be provided together or both omitted")
        else:
            right, down, forward = _euler_to_basis(yaw, pitch, roll)

        object.__setattr__(self, "direction", (float(forward[0]), float(forward[1]), float(forward[2])))
        object.__setattr__(self, "up", (float(-down[0]), float(-down[1]), float(-down[2])))

    def basis_cam_to_veh(self) -> np.ndarray:
        """3x3 orthonormal matrix with columns ``(right, down, forward)`` in vehicle frame."""
        assert self.direction is not None and self.up is not None
        right, down, forward = _dir_up_to_basis(self.direction, self.up)
        return np.column_stack((right, down, forward))

    def intrinsics_matrix(self) -> np.ndarray:
        """3x3 pinhole intrinsics matrix ``K``."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def scaled(self, out_width: int, out_height: int) -> RoadCameraCalibration:
        """Return calibration scaled to target image dimensions ``(out_width, out_height)``."""
        ow = _strict_int(out_width, "out_width")
        oh = _strict_int(out_height, "out_height")
        if ow <= 0 or oh <= 0:
            raise CalibrationError(f"target resolution must be positive, got {ow}x{oh}")
        if ow == self.width and oh == self.height:
            return self
        sx = float(ow) / float(self.width)
        sy = float(oh) / float(self.height)
        return RoadCameraCalibration(
            camera_id=self.camera_id,
            pos_m=self.pos_m,
            yaw_deg=self.yaw_deg,
            pitch_deg=self.pitch_deg,
            roll_deg=self.roll_deg,
            fov_v_deg=self.fov_v_deg,
            width=ow,
            height=oh,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            near_m=self.near_m,
            far_m=self.far_m,
            direction=self.direction,
            up=self.up,
            road_z_m=self.road_z_m,
            is_fallback=self.is_fallback,
            fallback_reason=self.fallback_reason,
            source=self.source,
        )

    def horizon_y_px(self, u_px: float | None = None) -> float | None:
        """Image row ``v`` of the level horizon (``ray_veh.z == 0``) at column ``u_px`` (default ``cx``)."""
        R = self.basis_cam_to_veh()
        rx_z = float(R[2, 0])
        ry_z = float(R[2, 1])
        rz_z = float(R[2, 2])
        if abs(ry_z) < 1e-12:
            return None
        u = self.cx if u_px is None else _strict_float(u_px, "u_px")
        xn = (u - self.cx) / self.fx
        yn = -(rx_z * xn + rz_z) / ry_z
        v = self.fy * yn + self.cy
        return float(v) if math.isfinite(v) else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "pos_m": list(self.pos_m),
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "roll_deg": self.roll_deg,
            "fov_v_deg": self.fov_v_deg,
            "resolution": [self.width, self.height],
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "near_m": self.near_m,
            "far_m": self.far_m,
            "road_z_m": self.road_z_m,
            "is_fallback": self.is_fallback,
            "fallback_reason": self.fallback_reason,
            "source": self.source,
        }


def default_fallback_calibration(
    camera_id: str = "main",
    *,
    resolution: tuple[int, int] = DEFAULT_MAIN_RESOLUTION,
    reason: str = "missing_calibration",
    road_z_m: float = 0.0,
) -> RoadCameraCalibration:
    """Explicit fallback main-camera calibration flagged with ``is_fallback=True``."""
    w = _strict_int(resolution[0], "resolution[0]")
    h = _strict_int(resolution[1], "resolution[1]")
    fx, fy, cx, cy = _derive_intrinsics(w, h, DEFAULT_MAIN_FOV_V_DEG)
    return RoadCameraCalibration(
        camera_id=camera_id or "main",
        pos_m=DEFAULT_MAIN_POS_M,
        yaw_deg=DEFAULT_MAIN_YAW_DEG,
        pitch_deg=DEFAULT_MAIN_PITCH_DEG,
        roll_deg=DEFAULT_MAIN_ROLL_DEG,
        fov_v_deg=DEFAULT_MAIN_FOV_V_DEG,
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        near_m=DEFAULT_NEAR_M,
        far_m=DEFAULT_FAR_M,
        road_z_m=road_z_m,
        is_fallback=True,
        fallback_reason=str(reason),
        source="fallback_default_main",
    )


def _parse_camera_entry(
    entry: Mapping[str, Any], *, camera_id: str, source: str, road_z_m: float
) -> RoadCameraCalibration:
    if not isinstance(entry, Mapping):
        raise CalibrationError("camera entry must be a mapping")

    cid = str(entry.get("id") or camera_id)
    pos = _parse_vec3(entry.get("pos_m"), "pos_m")

    res = entry.get("resolution")
    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise CalibrationError("resolution must be a [width, height] pair")
    width = _strict_int(res[0], "resolution[0]")
    height = _strict_int(res[1], "resolution[1]")
    if width <= 0 or height <= 0:
        raise CalibrationError(f"resolution must be positive, got {width}x{height}")

    fov_raw = entry.get("fov_v", entry.get("fov_v_deg"))
    fov_v = _strict_float(fov_raw, "fov_v")
    if not (0.0 < fov_v < 180.0):
        raise CalibrationError(f"fov_v must be in (0, 180), got {fov_v}")

    near_m = _strict_float(entry.get("near_m", DEFAULT_NEAR_M), "near_m")
    far_m = _strict_float(entry.get("far_m", DEFAULT_FAR_M), "far_m")

    # Intrinsics: prefer explicit intrinsics block when present, else derive from fov_v & resolution.
    intr = entry.get("intrinsics")
    if isinstance(intr, Mapping):
        if all(k in intr for k in ("fx", "fy", "cx", "cy")):
            fx = _strict_float(intr["fx"], "intrinsics.fx")
            fy = _strict_float(intr["fy"], "intrinsics.fy")
            cx = _strict_float(intr["cx"], "intrinsics.cx")
            cy = _strict_float(intr["cy"], "intrinsics.cy")
        elif isinstance(intr.get("K"), (list, tuple)) and len(intr["K"]) == 3:
            K = intr["K"]
            if not all(isinstance(row, (list, tuple)) and len(row) == 3 for row in K):
                raise CalibrationError("intrinsics.K must be 3x3")
            fx = _strict_float(K[0][0], "intrinsics.K[0][0]")
            fy = _strict_float(K[1][1], "intrinsics.K[1][1]")
            cx = _strict_float(K[0][2], "intrinsics.K[0][2]")
            cy = _strict_float(K[1][2], "intrinsics.K[1][2]")
        else:
            raise CalibrationError("intrinsics mapping missing fx/fy/cx/cy or K")
    elif intr is None:
        fx, fy, cx, cy = _derive_intrinsics(width, height, fov_v)
    else:
        raise CalibrationError("intrinsics must be a mapping or null")

    # Orientation: accept direction+up (encodes pitch/yaw/roll directly) or Euler angles.
    has_dir = entry.get("direction") is not None
    has_up = entry.get("up") is not None
    if has_dir and has_up:
        d3 = _parse_vec3(entry["direction"], "direction")
        u3 = _parse_vec3(entry["up"], "up")
        right, down, forward = _dir_up_to_basis(d3, u3)
        yaw_calc, pitch_calc, roll_calc = _basis_to_euler_deg(right, down, forward)
        yaw_deg = _strict_float(entry["yaw_deg"], "yaw_deg") if "yaw_deg" in entry and entry["yaw_deg"] is not None else yaw_calc
        pitch_deg = _strict_float(entry["pitch_deg"], "pitch_deg") if "pitch_deg" in entry and entry["pitch_deg"] is not None else pitch_calc
        roll_deg = _strict_float(entry["roll_deg"], "roll_deg") if "roll_deg" in entry and entry["roll_deg"] is not None else roll_calc
        return RoadCameraCalibration(
            camera_id=cid,
            pos_m=pos,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            fov_v_deg=fov_v,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            near_m=near_m,
            far_m=far_m,
            direction=(float(forward[0]), float(forward[1]), float(forward[2])),
            up=(float(-down[0]), float(-down[1]), float(-down[2])),
            road_z_m=road_z_m,
            is_fallback=False,
            fallback_reason=None,
            source=source,
        )
    if has_dir != has_up:
        raise CalibrationError("direction and up must both be present or both omitted")

    if "yaw_deg" not in entry or "pitch_deg" not in entry:
        raise CalibrationError("camera entry needs direction+up or yaw_deg+pitch_deg")
    yaw_deg = _strict_float(entry["yaw_deg"], "yaw_deg")
    pitch_deg = _strict_float(entry["pitch_deg"], "pitch_deg")
    roll_deg = _strict_float(entry.get("roll_deg", 0.0), "roll_deg")
    return RoadCameraCalibration(
        camera_id=cid,
        pos_m=pos,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        fov_v_deg=fov_v,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        near_m=near_m,
        far_m=far_m,
        road_z_m=road_z_m,
        is_fallback=False,
        fallback_reason=None,
        source=source,
    )


def load_camera_calibration(
    cameras_source: Path | str | Mapping[str, Any] | None,
    camera_id: str = "main",
    *,
    allow_fallback: bool = True,
    fallback_resolution: tuple[int, int] = DEFAULT_MAIN_RESOLUTION,
    road_z_m: float = 0.0,
) -> RoadCameraCalibration:
    """Load camera calibration from ``cameras.json`` (path, clip dir, or dict).

    When calibration is missing or invalid:
    - If ``allow_fallback=True`` (default), returns an explicit fallback calibration
      with ``is_fallback=True`` and ``fallback_reason`` populated.
    - If ``allow_fallback=False``, raises ``CalibrationError``.
    """

    def _fail(reason: str) -> RoadCameraCalibration:
        if not allow_fallback:
            raise CalibrationError(reason)
        return default_fallback_calibration(
            camera_id=camera_id,
            resolution=fallback_resolution,
            reason=reason,
            road_z_m=road_z_m,
        )

    if cameras_source is None:
        return _fail("cameras_source_is_none")

    source_label = "<dict>"
    data: Any
    if isinstance(cameras_source, (str, Path)):
        p = Path(cameras_source)
        if p.is_dir():
            p = p / "cameras.json"
        source_label = str(p)
        if not p.is_file():
            return _fail(f"missing_cameras_json:{p}")
        try:
            raw_text = p.read_text(encoding="utf-8-sig")
            data = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _fail(f"unreadable_cameras_json:{type(exc).__name__}")
    elif isinstance(cameras_source, Mapping):
        data = cameras_source
    else:
        return _fail(f"unsupported_cameras_source:{type(cameras_source).__name__}")

    if not isinstance(data, Mapping):
        return _fail("cameras_json_root_not_mapping")

    entry: Any = None
    if "cameras" in data:
        cams = data["cameras"]
        if isinstance(cams, list):
            for c in cams:
                if (
                    isinstance(c, Mapping)
                    and c.get("id") is not None
                    and str(c.get("id")) == camera_id
                ):
                    entry = c
                    break
        elif isinstance(cams, Mapping):
            entry = cams.get(camera_id)
        else:
            return _fail("cameras_field_invalid_type")
    elif "pos_m" in data or "id" in data:
        # Bare single-camera dict: only accept it when it carries no "id" or its
        # "id" matches the requested camera_id (never silently return another camera).
        own_id = data.get("id")
        if "id" not in data or own_id is None or str(own_id) == camera_id:
            entry = data

    if entry is None:
        return _fail(f"camera_id_not_found:{camera_id}")

    try:
        return _parse_camera_entry(entry, camera_id=camera_id, source=source_label, road_z_m=road_z_m)
    except CalibrationError as exc:
        return _fail(f"invalid_calibration:{exc}")


def vehicle_to_camera(pts_veh: np.ndarray, calib: RoadCameraCalibration) -> np.ndarray:
    """Transform ``(N, 3)`` GVD vehicle-frame points into camera frame ``(x_c, y_c, z_c)``."""
    pts = np.asarray(pts_veh, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts_veh must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    pos = np.array(calib.pos_m, dtype=np.float64)
    R = calib.basis_cam_to_veh()  # columns: right, down, forward
    with np.errstate(over="ignore", invalid="ignore"):
        rel = pts - pos[None, :]
        cam = rel @ R
    return cam


def camera_to_pixels(pts_cam: np.ndarray, calib: RoadCameraCalibration) -> np.ndarray:
    """Perspective-project ``(N, 3)`` camera-frame points with ``z_c > 0`` to ``(N, 2)`` ``(u, v)``."""
    pts = np.asarray(pts_cam, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts_cam must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    z = pts[:, 2]
    if np.any(~np.isfinite(pts)) or np.any(z <= 0.0):
        raise ValueError("camera_to_pixels requires finite points strictly in front of camera (z_c > 0)")
    with np.errstate(over="ignore", invalid="ignore"):
        u = calib.fx * (pts[:, 0] / z) + calib.cx
        v = calib.fy * (pts[:, 1] / z) + calib.cy
    out = np.column_stack((u, v))
    if not np.all(np.isfinite(out)):
        raise ValueError("projected pixel coordinates overflowed to non-finite")
    return out


def project_point_3d(
    x: float,
    y: float,
    z: float,
    calib: RoadCameraCalibration,
    *,
    clip_far: bool = True,
) -> tuple[float, float] | None:
    """Project one 3D vehicle-frame point to ``(u, v)``, or ``None`` if behind near plane / non-finite."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    cam = vehicle_to_camera(np.array([[x, y, z]], dtype=np.float64), calib)[0]
    if not np.all(np.isfinite(cam)):
        return None
    zc = float(cam[2])
    if zc < calib.near_m:
        return None
    if clip_far and zc > calib.far_m:
        return None
    u = calib.fx * (float(cam[0]) / zc) + calib.cx
    v = calib.fy * (float(cam[1]) / zc) + calib.cy
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (float(u), float(v))


def unproject_pixel_to_road(
    u: float,
    v: float,
    calib: RoadCameraCalibration,
    *,
    road_z_m: float | None = None,
    clip_far: bool = True,
) -> tuple[float, float, float] | None:
    """Intersect camera ray at pixel ``(u, v)`` with horizontal plane ``z = road_z_m``.

    Returns ``(x, y, road_z_m)`` in GVD vehicle frame, or ``None`` if the ray does not
    intersect the road plane in front of the camera (e.g. above/at horizon).
    """
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    rz = calib.road_z_m if road_z_m is None else float(road_z_m)
    if not math.isfinite(rz):
        return None
    ray_cam = np.array([(u - calib.cx) / calib.fx, (v - calib.cy) / calib.fy, 1.0], dtype=np.float64)
    if not np.all(np.isfinite(ray_cam)):
        return None
    R = calib.basis_cam_to_veh()
    ray_veh = R @ ray_cam
    dz = float(ray_veh[2])
    if abs(dz) < 1e-12:
        return None
    # Note: ray_cam[2] == 1.0, so parameter t equals camera-frame depth z_c!
    t = (rz - calib.pos_m[2]) / dz
    if not math.isfinite(t) or t < calib.near_m:
        return None
    if clip_far and t > calib.far_m:
        return None
    x = calib.pos_m[0] + t * float(ray_veh[0])
    y = calib.pos_m[1] + t * float(ray_veh[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (float(x), float(y), float(rz))


def _plane_intersection(a: np.ndarray, b: np.ndarray, plane_z: float) -> np.ndarray | None:
    """Intersection of segment ``a -> b`` with ``z = plane_z`` (overflow-safe).

    Uses halved z values so ``zb - za`` cannot overflow for |z| near 1e308, and a
    convex combination ``(1 - t) * a + t * b`` so ``b - a`` cannot overflow either.
    """
    za = float(a[2])
    zb = float(b[2])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denom = 0.5 * zb - 0.5 * za
        if not (abs(denom) > 0.0) or not math.isfinite(denom):
            return None
        t = (0.5 * float(plane_z) - 0.5 * za) / denom
        if not math.isfinite(t):
            return None
        t = min(1.0, max(0.0, t))
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        # Scale x/y by their max magnitude to keep the convex combination finite.
        inter = np.empty(3, dtype=np.float64)
        for k in range(2):
            m = max(abs(float(aa[k])), abs(float(bb[k])))
            if m > 0.0 and math.isfinite(m):
                inter[k] = m * ((1.0 - t) * (float(aa[k]) / m) + t * (float(bb[k]) / m))
            else:
                inter[k] = (1.0 - t) * float(aa[k]) + t * float(bb[k])
        inter[2] = plane_z
    if not np.all(np.isfinite(inter)):
        return None
    return inter


def _clip_polyline_halfspace(
    pts_cam: np.ndarray, *, plane_z: float, keep_ge: bool
) -> list[np.ndarray]:
    """Clip a 3D camera-frame polyline against ``z >= plane_z`` (or ``z <= plane_z``)."""
    n = pts_cam.shape[0]
    if n == 0:
        return []

    def _inside(z: float) -> bool:
        return (z >= plane_z) if keep_ge else (z <= plane_z)

    if n == 1:
        if np.all(np.isfinite(pts_cam[0])) and _inside(float(pts_cam[0, 2])):
            return [pts_cam.copy()]
        return []

    runs: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []

    def _flush() -> None:
        nonlocal cur
        if cur:
            runs.append(cur)
            cur = []

    for i in range(n - 1):
        a = pts_cam[i]
        b = pts_cam[i + 1]
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            _flush()
            continue
        za = float(a[2])
        zb = float(b[2])
        ina = _inside(za)
        inb = _inside(zb)

        if ina and inb:
            if not cur:
                cur.append(a.copy())
            cur.append(b.copy())
        elif ina and not inb:
            if not cur:
                cur.append(a.copy())
            inter = _plane_intersection(a, b, plane_z)
            if inter is not None:
                cur.append(inter)
            _flush()
        elif not ina and inb:
            _flush()
            inter = _plane_intersection(a, b, plane_z)
            if inter is not None:
                cur.append(inter)
            cur.append(b.copy())
        else:
            _flush()

    _flush()
    return [np.asarray(r, dtype=np.float64) for r in runs if len(r) > 0]


def clip_polyline_depth(
    pts_cam: np.ndarray, near_m: float, far_m: float | None = None
) -> list[np.ndarray]:
    """Clip a contiguous 3D camera-frame polyline to ``near_m <= z_c <= far_m``."""
    runs = _clip_polyline_halfspace(pts_cam, plane_z=near_m, keep_ge=True)
    if far_m is None:
        return runs
    out: list[np.ndarray] = []
    for run in runs:
        out.extend(_clip_polyline_halfspace(run, plane_z=far_m, keep_ge=False))
    return out


def _clip_polygon_halfspace(
    poly: np.ndarray, *, plane_z: float, keep_ge: bool
) -> np.ndarray | None:
    """Sutherland-Hodgman 3D polygon clip against ``z >= plane_z`` or ``z <= plane_z``."""
    m = poly.shape[0]
    if m < 3 or not np.all(np.isfinite(poly)):
        return None

    def _inside(z: float) -> bool:
        return (z >= plane_z) if keep_ge else (z <= plane_z)

    out: list[np.ndarray] = []
    for i in range(m):
        a = poly[i]
        b = poly[(i + 1) % m]
        za = float(a[2])
        zb = float(b[2])
        ina = _inside(za)
        inb = _inside(zb)
        if ina and inb:
            out.append(b)
        elif ina and not inb:
            inter = _plane_intersection(a, b, plane_z)
            if inter is not None:
                out.append(inter)
        elif not ina and inb:
            inter = _plane_intersection(a, b, plane_z)
            if inter is not None:
                out.append(inter)
            out.append(b)
    if len(out) < 3:
        return None
    arr = np.asarray(out, dtype=np.float64)
    return arr if np.all(np.isfinite(arr)) else None


def clip_polygon_depth(
    poly_cam: np.ndarray, near_m: float, far_m: float | None = None
) -> np.ndarray | None:
    """Clip a 3D camera-frame polygon to ``near_m <= z_c <= far_m``."""
    clipped = _clip_polygon_halfspace(poly_cam, plane_z=near_m, keep_ge=True)
    if clipped is None:
        return None
    if far_m is not None:
        clipped = _clip_polygon_halfspace(clipped, plane_z=far_m, keep_ge=False)
    return clipped


def extract_masked_waypoints(
    plan_traj: Any,
    plan_mask: Any,
    *,
    mask_threshold: float = 0.5,
    road_z_m: float = 0.0,
    has_z: bool = False,
) -> tuple[list[np.ndarray], int, int]:
    """Split ``plan_traj`` into contiguous 3D ``(M, 3)`` runs honoring ``plan_mask``.

    Parameters
    ----------
    plan_traj : array-like, shape ``(K, >=2)``
        Waypoints in GVD vehicle frame: ``(x, y)``, ``(x, y, z)`` (when ``has_z=True``),
        or ``(x, y, yaw, speed, ...)``.
    plan_mask : array-like, shape ``(K,)`` (REQUIRED)
        Validity mask (bool or numeric; valid iff finite and ``>= mask_threshold``).
        Zero-padded tail entries are dropped and interior masked gaps split the path
        into separate runs so no bow-tie line ever jumps back to origin.
    """
    if plan_mask is None:
        raise ValueError("plan_mask is required to prevent projecting zero-padded tail waypoints")
    if isinstance(mask_threshold, bool) or not isinstance(mask_threshold, (int, float, np.integer, np.floating)):
        raise ValueError("mask_threshold must be a finite number")
    thresh = float(mask_threshold)
    if not math.isfinite(thresh):
        raise ValueError("mask_threshold must be finite")
    rz = _strict_float(road_z_m, "road_z_m")

    traj = np.asarray(plan_traj, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] < 2:
        raise ValueError(f"plan_traj must have shape (K, >=2), got {traj.shape}")
    if has_z and traj.shape[1] < 3:
        raise ValueError(f"has_z=True requires plan_traj with >=3 columns, got {traj.shape}")

    mask_arr = np.asarray(plan_mask)
    if mask_arr.ndim != 1 or mask_arr.shape[0] != traj.shape[0]:
        raise ValueError(
            f"plan_mask must be 1D with length {traj.shape[0]}, got shape {mask_arr.shape}"
        )

    if mask_arr.dtype == np.bool_:
        valid_mask = mask_arr
    else:
        try:
            mf = mask_arr.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"plan_mask must be bool or numeric: {exc}") from exc
        valid_mask = np.isfinite(mf) & (mf >= thresh)

    runs: list[np.ndarray] = []
    cur: list[tuple[float, float, float]] = []
    valid_count = 0
    masked_count = 0

    for i in range(traj.shape[0]):
        if not bool(valid_mask[i]):
            masked_count += 1
            if cur:
                runs.append(np.asarray(cur, dtype=np.float64))
                cur = []
            continue
        x = float(traj[i, 0])
        y = float(traj[i, 1])
        z = float(traj[i, 2]) if has_z else rz
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            masked_count += 1
            if cur:
                runs.append(np.asarray(cur, dtype=np.float64))
                cur = []
            continue
        valid_count += 1
        cur.append((x, y, z))

    if cur:
        runs.append(np.asarray(cur, dtype=np.float64))

    return runs, valid_count, masked_count


def _check_step_m(step_m: Any) -> float:
    if isinstance(step_m, (bool, np.bool_)):
        raise ValueError(f"step_m must be a positive finite number, got bool {step_m!r}")
    try:
        step = float(step_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"step_m must be positive and finite, got {step_m!r}") from exc
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"step_m must be positive and finite, got {step_m!r}")
    return step


def _segment_lengths(pts: np.ndarray) -> np.ndarray:
    """Overflow-safe Euclidean lengths of consecutive segments of ``(N, >=2)`` points."""
    n = pts.shape[0]
    out = np.zeros(max(0, n - 1), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i in range(n - 1):
            a = np.asarray(pts[i], dtype=np.float64)
            b = np.asarray(pts[i + 1], dtype=np.float64)
            d = b - a
            if not np.all(np.isfinite(d)):
                # Difference overflowed: compute in halved coordinates.
                d = 0.5 * b - 0.5 * a
                scale2 = 2.0
            else:
                scale2 = 1.0
            m = float(np.max(np.abs(d))) if d.size else 0.0
            if not math.isfinite(m):
                out[i] = math.inf
                continue
            if m == 0.0:
                out[i] = 0.0
                continue
            out[i] = scale2 * m * float(np.sqrt(np.sum((d / m) ** 2)))
    return out


def _densify_run(pts: np.ndarray, step_m: float | None) -> np.ndarray:
    """Linearly densify a 3D polyline so no segment exceeds ``step_m`` metres."""
    if step_m is not None:
        _check_step_m(step_m)
    if step_m is None or pts.shape[0] < 2:
        return pts
    step = float(step_m)
    lens = _segment_lengths(pts)
    out: list[np.ndarray] = [pts[0]]
    for i in range(pts.shape[0] - 1):
        a = pts[i]
        b = pts[i + 1]
        seg_len = float(lens[i])
        if math.isfinite(seg_len) and seg_len <= 1e-9:
            # Degenerate (duplicate) segment: keep previous behavior of skipping.
            continue
        if not math.isfinite(seg_len) or seg_len / step > 2000.0:
            # Huge/non-finite segment: keep both endpoints without subdividing,
            # never drop the segment.
            out.append(np.asarray(b, dtype=np.float64).copy())
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            d = b - a
        n_sub = max(1, int(math.ceil(seg_len / step)))
        n_sub = min(n_sub, 2000)
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            with np.errstate(over="ignore", invalid="ignore"):
                if np.all(np.isfinite(d)):
                    out.append(a + t * d)
                else:
                    out.append((1.0 - t) * a + t * b)
    return np.asarray(out, dtype=np.float64)


def _safe_delta(b: float, a: float) -> float:
    """Overflow-safe ``b - a`` (halved coordinates when the difference overflows)."""
    b = float(b)
    a = float(a)
    with np.errstate(over="ignore", invalid="ignore"):
        d = b - a
        if not math.isfinite(d) and math.isfinite(a) and math.isfinite(b):
            d = 2.0 * (0.5 * b - 0.5 * a)
    return float(d)


def _safe_hypot(dx: float, dy: float) -> float:
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return math.inf
    m = max(abs(dx), abs(dy))
    if m == 0.0:
        return 0.0
    return m * math.hypot(dx / m, dy / m)


def _compute_xy_normals(pts: np.ndarray) -> np.ndarray:
    """Compute unit right-hand lateral normals ``(ty, -tx, 0)`` along a 3D polyline."""
    n = pts.shape[0]
    normals = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return normals
    if n == 1:
        normals[0] = (1.0, 0.0, 0.0)
        return normals

    for i in range(n):
        if i == 0:
            dx = _safe_delta(pts[1, 0], pts[0, 0])
            dy = _safe_delta(pts[1, 1], pts[0, 1])
        elif i == n - 1:
            dx = _safe_delta(pts[n - 1, 0], pts[n - 2, 0])
            dy = _safe_delta(pts[n - 1, 1], pts[n - 2, 1])
        else:
            dx = _safe_delta(pts[i + 1, 0], pts[i - 1, 0])
            dy = _safe_delta(pts[i + 1, 1], pts[i - 1, 1])
            if _safe_hypot(dx, dy) < 1e-9:
                dx = _safe_delta(pts[i + 1, 0], pts[i, 0])
                dy = _safe_delta(pts[i + 1, 1], pts[i, 1])
        norm = _safe_hypot(dx, dy)
        if not math.isfinite(norm) or norm < 1e-9:
            normals[i] = normals[i - 1] if i > 0 else (1.0, 0.0, 0.0)
        else:
            # GVD frame: +X right, +Y forward. Forward tangent (0, 1) -> right normal (+1, 0).
            normals[i] = (dy / norm, -dx / norm, 0.0)
    return normals


@dataclass(frozen=True)
class ProjectedTrajectoryResult:
    """Projected centerline trajectory runs in camera pixel coordinates."""

    runs_px: tuple[np.ndarray, ...]
    valid_waypoint_count: int
    masked_waypoint_count: int
    clipped_behind_count: int
    used_fallback: bool
    fallback_reason: str | None
    calibration: RoadCameraCalibration
    horizon_y_px: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs_px": [r.tolist() for r in self.runs_px],
            "valid_waypoint_count": self.valid_waypoint_count,
            "masked_waypoint_count": self.masked_waypoint_count,
            "clipped_behind_count": self.clipped_behind_count,
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "horizon_y_px": self.horizon_y_px,
            "calibration": self.calibration.to_dict(),
        }


@dataclass(frozen=True)
class ProjectedRibbonResult:
    """Projected 3D road-surface ribbon geometry in camera pixel coordinates."""

    centerline_runs_px: tuple[np.ndarray, ...]
    left_edge_runs_px: tuple[np.ndarray, ...]
    right_edge_runs_px: tuple[np.ndarray, ...]
    quads_px: tuple[np.ndarray, ...]
    valid_waypoint_count: int
    masked_waypoint_count: int
    clipped_behind_count: int
    used_fallback: bool
    fallback_reason: str | None
    calibration: RoadCameraCalibration
    horizon_y_px: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "centerline_runs_px": [r.tolist() for r in self.centerline_runs_px],
            "left_edge_runs_px": [r.tolist() for r in self.left_edge_runs_px],
            "right_edge_runs_px": [r.tolist() for r in self.right_edge_runs_px],
            "quad_count": len(self.quads_px),
            "valid_waypoint_count": self.valid_waypoint_count,
            "masked_waypoint_count": self.masked_waypoint_count,
            "clipped_behind_count": self.clipped_behind_count,
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "horizon_y_px": self.horizon_y_px,
            "calibration": self.calibration.to_dict(),
        }


def _resolve_calib(
    calib: RoadCameraCalibration | Path | str | Mapping[str, Any] | None,
    *,
    camera_id: str,
    allow_fallback: bool,
    output_size: tuple[int, int] | None,
    road_z_m: float,
) -> RoadCameraCalibration:
    if isinstance(calib, RoadCameraCalibration):
        c = calib
    else:
        fb_res = output_size if output_size is not None else DEFAULT_MAIN_RESOLUTION
        c = load_camera_calibration(
            calib,
            camera_id=camera_id,
            allow_fallback=allow_fallback,
            fallback_resolution=fb_res,
            road_z_m=road_z_m,
        )
    if output_size is not None:
        c = c.scaled(output_size[0], output_size[1])
    return c


def project_trajectory(
    plan_traj: Any,
    plan_mask: Any,
    calibration: RoadCameraCalibration | Path | str | Mapping[str, Any] | None,
    *,
    camera_id: str = "main",
    mask_threshold: float = 0.5,
    road_z_m: float | None = None,
    has_z: bool = False,
    step_m: float | None = None,
    output_size: tuple[int, int] | None = None,
    clip_far: bool = True,
    allow_fallback: bool = True,
) -> ProjectedTrajectoryResult:
    """Project a masked vehicle-frame trajectory onto the camera image plane."""
    base_rz = 0.0 if road_z_m is None else _strict_float(road_z_m, "road_z_m")
    calib = _resolve_calib(
        calibration,
        camera_id=camera_id,
        allow_fallback=allow_fallback,
        output_size=output_size,
        road_z_m=base_rz,
    )
    eff_rz = calib.road_z_m if road_z_m is None else base_rz
    runs_3d, valid_count, masked_count = extract_masked_waypoints(
        plan_traj,
        plan_mask,
        mask_threshold=mask_threshold,
        road_z_m=eff_rz,
        has_z=has_z,
    )

    far_lim = calib.far_m if clip_far else None
    runs_px: list[np.ndarray] = []
    clipped_behind = 0

    for run in runs_3d:
        dense = _densify_run(run, step_m)
        cam = vehicle_to_camera(dense, calib)
        behind_mask = (~np.isfinite(cam[:, 2])) | (cam[:, 2] < calib.near_m)
        clipped_behind += int(np.sum(behind_mask))
        for seg in clip_polyline_depth(cam, calib.near_m, far_lim):
            try:
                px = camera_to_pixels(seg, calib)
            except ValueError:
                continue
            runs_px.append(px)

    return ProjectedTrajectoryResult(
        runs_px=tuple(runs_px),
        valid_waypoint_count=valid_count,
        masked_waypoint_count=masked_count,
        clipped_behind_count=clipped_behind,
        used_fallback=calib.is_fallback,
        fallback_reason=calib.fallback_reason,
        calibration=calib,
        horizon_y_px=calib.horizon_y_px(),
    )


def project_ribbon(
    plan_traj: Any,
    plan_mask: Any,
    calibration: RoadCameraCalibration | Path | str | Mapping[str, Any] | None,
    *,
    camera_id: str = "main",
    half_width_m: float | Callable[[float], float] = DEFAULT_RIBBON_HALF_WIDTH_M,
    mask_threshold: float = 0.5,
    road_z_m: float | None = None,
    has_z: bool = False,
    step_m: float | None = 0.5,
    output_size: tuple[int, int] | None = None,
    clip_far: bool = True,
    allow_fallback: bool = True,
) -> ProjectedRibbonResult:
    """Project a masked 3D road-surface trajectory ribbon into camera pixels.

    Builds left/right edges on the road plane, clips centerline, edges, and each
    ribbon quad analytically against ``z_c = near_m`` (and ``far_m``) in 3D camera
    space, then projects to 2D pixel coordinates.
    """
    if not callable(half_width_m):
        hw_const = _arg_float(half_width_m, "half_width_m")
        if hw_const <= 0.0:
            raise ValueError(f"half_width_m must be positive, got {hw_const}")
    else:
        hw_const = None

    base_rz = 0.0 if road_z_m is None else _strict_float(road_z_m, "road_z_m")
    calib = _resolve_calib(
        calibration,
        camera_id=camera_id,
        allow_fallback=allow_fallback,
        output_size=output_size,
        road_z_m=base_rz,
    )
    eff_rz = calib.road_z_m if road_z_m is None else base_rz
    runs_3d, valid_count, masked_count = extract_masked_waypoints(
        plan_traj,
        plan_mask,
        mask_threshold=mask_threshold,
        road_z_m=eff_rz,
        has_z=has_z,
    )

    far_lim = calib.far_m if clip_far else None
    center_px: list[np.ndarray] = []
    left_px: list[np.ndarray] = []
    right_px: list[np.ndarray] = []
    quads_px: list[np.ndarray] = []
    clipped_behind = 0

    for run in runs_3d:
        dense = _densify_run(run, step_m)
        if dense.shape[0] == 0:
            continue

        normals = _compute_xy_normals(dense)
        if hw_const is not None:
            widths = np.full(dense.shape[0], hw_const, dtype=np.float64)
        else:
            if dense.shape[0] > 1:
                seg_lens = _segment_lengths(dense[:, :2])
                acc = [0.0]
                for sl in seg_lens:
                    sl_f = float(sl) if math.isfinite(float(sl)) else _ARC_CAP
                    prev = acc[-1]
                    acc.append(_ARC_CAP if (sl_f >= _ARC_CAP or prev >= _ARC_CAP - sl_f) else prev + sl_f)
                arc_s = np.asarray(acc, dtype=np.float64)
            else:
                arc_s = np.array([0.0], dtype=np.float64)
            # Keep arc length finite so callbacks never see inf.
            arc_s = np.where(np.isfinite(arc_s), arc_s, _ARC_CAP)
            arc_s = np.minimum(arc_s, _ARC_CAP)
            w_list = []
            last_w: float | None = None
            for s in arc_s:
                s_f = float(s)
                try:
                    raw_w = half_width_m(s_f)
                except (OverflowError, FloatingPointError):
                    raw_w = math.inf
                # Hold the previous width ONLY for positive-infinity overflow of the
                # callback (e.g. linear width at an extreme arc length). NaN, None,
                # bool and non-numeric values are invalid and always raise ValueError.
                if (
                    last_w is not None
                    and isinstance(raw_w, (float, np.floating))
                    and not isinstance(raw_w, (bool, np.bool_))
                    and math.isinf(float(raw_w))
                    and float(raw_w) > 0.0
                ):
                    w = last_w
                else:
                    w = _arg_float(raw_w, "half_width_m(s)")
                if w <= 0.0:
                    raise ValueError(f"half_width_m({s_f}) must be positive, got {w}")
                last_w = w
                w_list.append(w)
            widths = np.asarray(w_list, dtype=np.float64)

        with np.errstate(over="ignore", invalid="ignore"):
            left_3d = dense - normals * widths[:, None]
            right_3d = dense + normals * widths[:, None]

        cam_c = vehicle_to_camera(dense, calib)
        cam_l = vehicle_to_camera(left_3d, calib)
        cam_r = vehicle_to_camera(right_3d, calib)

        clipped_behind += int(np.sum((~np.isfinite(cam_c[:, 2])) | (cam_c[:, 2] < calib.near_m)))

        for seg in clip_polyline_depth(cam_c, calib.near_m, far_lim):
            try:
                center_px.append(camera_to_pixels(seg, calib))
            except ValueError:
                pass
        for seg in clip_polyline_depth(cam_l, calib.near_m, far_lim):
            try:
                left_px.append(camera_to_pixels(seg, calib))
            except ValueError:
                pass
        for seg in clip_polyline_depth(cam_r, calib.near_m, far_lim):
            try:
                right_px.append(camera_to_pixels(seg, calib))
            except ValueError:
                pass

        for i in range(dense.shape[0] - 1):
            quad_cam = np.vstack((cam_l[i], cam_r[i], cam_r[i + 1], cam_l[i + 1]))
            clipped_poly = clip_polygon_depth(quad_cam, calib.near_m, far_lim)
            if clipped_poly is None:
                continue
            try:
                poly_px = camera_to_pixels(clipped_poly, calib)
            except ValueError:
                continue
            quads_px.append(poly_px)

    return ProjectedRibbonResult(
        centerline_runs_px=tuple(center_px),
        left_edge_runs_px=tuple(left_px),
        right_edge_runs_px=tuple(right_px),
        quads_px=tuple(quads_px),
        valid_waypoint_count=valid_count,
        masked_waypoint_count=masked_count,
        clipped_behind_count=clipped_behind,
        used_fallback=calib.is_fallback,
        fallback_reason=calib.fallback_reason,
        calibration=calib,
        horizon_y_px=calib.horizon_y_px(),
    )
