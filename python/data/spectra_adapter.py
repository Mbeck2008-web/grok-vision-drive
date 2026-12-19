"""Opt-in SPECTRA -> GVD adapter (forward-cam depth/support/moving + #381 plan targets).

SPECTRA (LITIS, CC BY-NC-SA 4.0) is never bundled in the repo; point this module at a
local unpacked sequence root holding calib.yaml, pairs.csv, rgb/, depth/ and
lidar_ins/traj.txt. Nothing here is imported by training, inference or safety paths.

Conventions
-----------
* SPECTRA depth/ PNGs live on the rectified left RGB image; rgb/ is raw (distorted).
  rectify_rgb maps raw left RGB onto the depth grid.
* Depth PNG uint16, metres = value / 256, 0 = no depth -> NaN here. Also exposed as
  GVD uint16 cm (0 = invalid), the collector's <cam>_depth encoding.
* support uint8: 0 measured, 1..254 filled (px to nearest measured), 255 no depth.
* moving uint8: 255 = moving object, 0 = not.
* GVD ego frame: x right, y forward, z up; yaw CCW positive (left turn > 0), same as
  python.collect.signal_labels.world_to_ego / #381 plan_labels.
* SPECTRA traj.txt poses are the LiDAR body (x forward, y left, z up) in local ENU.
  The ego frame is the rectified left camera turned into FLU:
  R_world_ego = R_world_lidar @ (M @ R_rect_left @ R_rgb_left_lidar)^T,
  M = [[1,0,0],[0,0,1],[0,-1,0]] (cam x right, y down, z fwd -> x right, y fwd, z up).
* Plan targets follow #381: 33 horizons 10 * (i/32)**2 s, plan float32 (K, 4)
  = (x, y, yaw, speed), plan_mask float32 (K,), masked entries 0.0, horizon 0 is
  (0, 0, 0, speed_t0). No interpolation across gaps > max_gap_s or past the end.
  Plan x/y use the horizontal (ground-projected) ego heading like #381 world_to_ego;
  plan_xyz keeps z = ENU height difference.

Frame gating (valid=False + invalid_reasons): missing_depth (no depth files, the edge
pairs), depth_status_not_ok (frames.csv status != ok, e.g. unsure), empty_depth (0 finite
dense pixels), missing_pose (t outside traj.txt span plus pose_edge_tol_s, default one
median pose period). incomplete_future_plan is only a gate when
require_complete_plan=True (a 4.7 s clip never has the full 10 s #381 horizon);
otherwise it is reported as plan_complete=False and in plan_mask.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

try:  # optional: only rectify_rgb needs it
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # type: ignore

DEPTH_SCALE = 256.0  # SPECTRA: depth_m = uint16 / 256
GVD_DEPTH_CM_MAX = 65535  # python.data.raw_frames.DEPTH_CM_MAX

# #381 python/train/plan_labels.py constants (duplicated so this works on main before #381 merges).
PLAN_STEPS = 33
PLAN_HORIZON_S = 10.0
PLAN_T_IDXS: tuple[float, ...] = tuple(PLAN_HORIZON_S * (i / float(PLAN_STEPS - 1)) ** 2 for i in range(PLAN_STEPS))
PLAN_FIELDS: tuple[str, ...] = ("x", "y", "yaw", "speed")
DEFAULT_MAX_GAP_S = 1.0

CAM_TO_GVD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

REASON_MISSING_DEPTH = "missing_depth"
REASON_EMPTY_DEPTH = "empty_depth"
REASON_STATUS = "depth_status_not_ok"
REASON_MISSING_POSE = "missing_pose"
REASON_INCOMPLETE_PLAN = "incomplete_future_plan"


class SpectraFormatError(ValueError):
    """A SPECTRA file is missing or malformed."""


# ----------------------------------------------------------------------------- utils
def wrap_yaw(a: Any) -> Any:
    """Wrap radians to (-pi, pi] (same as #381 wrap_yaw)."""
    arr = np.asarray(a, dtype=np.float64)
    w = np.arctan2(np.sin(arr), np.cos(arr))
    w = np.where(w <= -math.pi, math.pi, w)
    return float(w) if np.isscalar(a) or arr.ndim == 0 else w


def quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = _unit_quat(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _unit_quat(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-9:
        raise SpectraFormatError(f"bad quaternion {q.tolist()}")
    return q / n


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    """Spherical interpolation of two quaternions (xyzw); inputs are normalized first."""
    q0 = _unit_quat(q0)
    q1 = _unit_quat(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(max(-1.0, min(1.0, d)))
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def _read_png(path: Path) -> np.ndarray:
    if cv2 is not None:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SpectraFormatError(f"cannot read PNG {path}")
        return img
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise SpectraFormatError("need cv2 or Pillow to read PNG") from exc
    with Image.open(path) as im:
        return np.array(im)


def _mat(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except Exception as exc:
        raise SpectraFormatError(f"calib.yaml: {name} is not numeric") from exc
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise SpectraFormatError(f"calib.yaml: {name} must be finite {shape}, got {arr.shape}")
    return arr


# ----------------------------------------------------------------------------- calib
@dataclass
class CameraCalib:
    name: str
    model: str
    resolution: tuple[int, int]
    K: np.ndarray
    distortion: np.ndarray


@dataclass
class SpectraCalib:
    sequence: str
    cameras: dict[str, CameraCalib]
    extrinsics: dict[str, np.ndarray]
    image_size_wh: tuple[int, int]
    R_rect_left: np.ndarray
    P_rect_left: np.ndarray
    R_rect_right: np.ndarray | None
    P_rect_right: np.ndarray | None
    baseline_m: float
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def K_rect(self) -> np.ndarray:
        return self.P_rect_left[:, :3].copy()

    @property
    def rect_intrinsics(self) -> dict[str, float]:
        P = self.P_rect_left
        return {"fx": float(P[0, 0]), "fy": float(P[1, 1]), "cx": float(P[0, 2]), "cy": float(P[1, 2])}

    def T_rgb_left_trajectory(self) -> np.ndarray:
        if "T_rgb_left_trajectory" in self.extrinsics:
            return self.extrinsics["T_rgb_left_trajectory"]
        if "T_rgb_left_lidar" in self.extrinsics:
            return self.extrinsics["T_rgb_left_lidar"]
        raise SpectraFormatError("calib.yaml: missing extrinsics.T_rgb_left_trajectory")

    def R_lidar_ego(self) -> np.ndarray:
        """Rotation lidar-body -> GVD ego (rectified left cam as FLU)."""
        R_rect_lidar = self.R_rect_left @ self.T_rgb_left_trajectory()[:3, :3]
        return (CAM_TO_GVD @ R_rect_lidar).T


def _resolution(res: Any, name: Any) -> tuple[int, int]:
    """Validate cameras.<name>.resolution: [width, height], finite and > 0."""
    if isinstance(res, (str, bytes)) or not isinstance(res, Sequence) or len(res) != 2:
        raise SpectraFormatError(f"calib.yaml: cameras.{name}.resolution must be [width, height], got {res!r}")
    out = []
    for v in res:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise SpectraFormatError(f"calib.yaml: cameras.{name}.resolution must be numeric, got {res!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0:
            raise SpectraFormatError(f"calib.yaml: cameras.{name}.resolution must be finite and > 0, got {res!r}")
        out.append(int(round(fv)))
    return out[0], out[1]


def load_calib(path: str | Path) -> SpectraCalib:
    path = Path(path)
    if path.is_dir():
        path = path / "calib.yaml"
    if not path.is_file():
        raise SpectraFormatError(f"missing calibration {path}")
    if yaml is None:
        raise SpectraFormatError("PyYAML is required to read calib.yaml")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SpectraFormatError(f"calib.yaml: cannot parse {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise SpectraFormatError("calib.yaml: top level must be a mapping")
    cams_raw = raw.get("cameras")
    if not isinstance(cams_raw, Mapping) or "rgb_left" not in cams_raw:
        raise SpectraFormatError("calib.yaml: missing cameras.rgb_left")
    cams: dict[str, CameraCalib] = {}
    for name, c in cams_raw.items():
        if not isinstance(c, Mapping):
            raise SpectraFormatError(f"calib.yaml: cameras.{name} must be a mapping")
        fu, fv, cu, cv_ = _mat(c.get("intrinsics_fu_fv_cu_cv"), (4,), f"cameras.{name}.intrinsics_fu_fv_cu_cv")
        try:
            dist = np.asarray(c.get("distortion", [0, 0, 0, 0]), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise SpectraFormatError(f"calib.yaml: cameras.{name}.distortion is not numeric") from exc
        if not np.all(np.isfinite(dist)):
            raise SpectraFormatError(f"calib.yaml: cameras.{name}.distortion must be finite, got {dist.tolist()}")
        cams[str(name)] = CameraCalib(
            name=str(name), model=str(c.get("model", "")), resolution=_resolution(c.get("resolution", [0, 0]), name),
            K=np.array([[fu, 0.0, cu], [0.0, fv, cv_], [0.0, 0.0, 1.0]]), distortion=dist,
        )
    ext_raw = raw.get("extrinsics") or {}
    if not isinstance(ext_raw, Mapping):
        raise SpectraFormatError("calib.yaml: extrinsics must be a mapping")
    ext = {str(k): _mat(v, (4, 4), f"extrinsics.{k}") for k, v in ext_raw.items()}
    sr = raw.get("stereo_rectification")
    if not isinstance(sr, Mapping):
        raise SpectraFormatError("calib.yaml: missing stereo_rectification")
    wh = sr.get("image_size_wh", list(cams["rgb_left"].resolution))
    calib = SpectraCalib(
        sequence=str(raw.get("sequence", "")),
        cameras=cams,
        extrinsics=ext,
        image_size_wh=(int(wh[0]), int(wh[1])),
        R_rect_left=_mat(sr.get("R_rect_left"), (3, 3), "stereo_rectification.R_rect_left"),
        P_rect_left=_mat(sr.get("P_rect_left"), (3, 4), "stereo_rectification.P_rect_left"),
        R_rect_right=_mat(sr["R_rect_right"], (3, 3), "stereo_rectification.R_rect_right") if "R_rect_right" in sr else None,
        P_rect_right=_mat(sr["P_rect_right"], (3, 4), "stereo_rectification.P_rect_right") if "P_rect_right" in sr else None,
        baseline_m=float(sr.get("baseline_m", float("nan"))),
        raw=dict(raw),
    )
    calib.T_rgb_left_trajectory()
    return calib


def rectify_rgb(img: np.ndarray, calib: SpectraCalib, side: str = "left", interpolation: int | None = None) -> np.ndarray:
    """Raw (distorted) RGB -> rectified image on the depth grid (calib.yaml recipe)."""
    if cv2 is None:
        raise SpectraFormatError("rectify_rgb needs OpenCV (cv2); use rectify=False to get raw distorted RGB")
    cam = calib.cameras.get(f"rgb_{side}")
    if cam is None:
        raise SpectraFormatError(f"calib.yaml: missing cameras.rgb_{side}")
    if side == "left":
        R, P = calib.R_rect_left, calib.P_rect_left
    else:
        if calib.R_rect_right is None or calib.P_rect_right is None:
            raise SpectraFormatError("calib.yaml: missing right rectification")
        R, P = calib.R_rect_right, calib.P_rect_right
    size = tuple(int(v) for v in calib.image_size_wh)
    m1, m2 = cv2.initUndistortRectifyMap(cam.K, cam.distortion, R, P[:, :3], size, cv2.CV_32FC1)
    interp = cv2.INTER_LINEAR if interpolation is None else interpolation
    return cv2.remap(img, m1, m2, interp, borderMode=cv2.BORDER_CONSTANT)


# ----------------------------------------------------------------------------- labels
def decode_depth(png: np.ndarray) -> np.ndarray:
    """uint16 PNG -> float32 metres, 0 -> NaN."""
    if png.dtype != np.uint16:
        raise SpectraFormatError(f"depth PNG must be uint16, got {png.dtype}")
    d = png.astype(np.float32) / np.float32(DEPTH_SCALE)
    d[png == 0] = np.nan
    return d


def depth_m_to_gvd_cm(depth_m: np.ndarray) -> np.ndarray:
    """Metres (NaN invalid) -> GVD uint16 cm, 0 = invalid."""
    cm = np.nan_to_num(depth_m.astype(np.float64) * 100.0, nan=0.0, posinf=0.0)
    return np.clip(np.rint(cm), 0, GVD_DEPTH_CM_MAX).astype(np.uint16)


def decode_support(png: np.ndarray, tau_px: float = 8.0) -> dict[str, np.ndarray]:
    if png.dtype != np.uint8:
        raise SpectraFormatError(f"support PNG must be uint8, got {png.dtype}")
    if not tau_px > 0:
        raise ValueError(f"tau_px must be > 0, got {tau_px}")
    measured = png == 0
    valid = png < 255
    w = np.where(valid, np.exp(-png.astype(np.float32) / np.float32(tau_px)), 0.0).astype(np.float32)
    w[measured] = 1.0
    return {"support_dist": png.copy(), "measured_mask": measured, "support_valid_mask": valid, "support_weight": w}


def decode_moving(png: np.ndarray) -> np.ndarray:
    if png.dtype != np.uint8:
        raise SpectraFormatError(f"moving PNG must be uint8, got {png.dtype}")
    return png >= 128


# ----------------------------------------------------------------------------- trajectory
class Trajectory:
    def __init__(self, t: np.ndarray, pos: np.ndarray, quat: np.ndarray, R_lidar_ego: np.ndarray) -> None:
        order = np.argsort(t, kind="stable")
        t, pos, quat = t[order], pos[order], quat[order]
        keep = np.concatenate([[True], np.diff(t) > 0]) if len(t) else np.zeros(0, bool)
        self.t, self.pos, self.quat = t[keep], pos[keep], quat[keep]
        quat_arr = np.asarray(self.quat, dtype=np.float64).reshape(-1, 4)
        norms = np.linalg.norm(quat_arr, axis=1)
        bad = ~np.isfinite(norms) | (norms < 1e-9)
        if np.any(bad):
            raise SpectraFormatError(f"traj.txt: {int(bad.sum())} zero or non-finite quaternion(s)")
        self.quat = quat_arr / norms[:, None]
        self.R_lidar_ego = np.asarray(R_lidar_ego, dtype=np.float64)
        self._R = [quat_xyzw_to_rot(q) for q in self.quat]
        self._speed = self._compute_speed()

    def _compute_speed(self) -> np.ndarray:
        n = len(self.t)
        if n < 2:
            return np.zeros(n)
        v = np.linalg.norm(np.diff(self.pos[:, :2], axis=0), axis=1) / np.diff(self.t)  # horizontal
        sp = np.empty(n)
        sp[0], sp[-1] = v[0], v[-1]
        if n > 2:
            sp[1:-1] = np.linalg.norm(self.pos[2:, :2] - self.pos[:-2, :2], axis=1) / (self.t[2:] - self.t[:-2])
        return sp

    def bracket(self, t: float, edge_tol_s: float = 0.0) -> tuple[int, int, float] | None:
        if len(self.t) == 0 or not math.isfinite(t):
            return None
        if t < self.t[0] - edge_tol_s - 1e-9 or t > self.t[-1] + edge_tol_s + 1e-9:
            return None
        if t <= self.t[0]:
            return 0, 0, 0.0
        if t >= self.t[-1]:
            n = len(self.t) - 1
            return n, n, 0.0
        hi = int(np.searchsorted(self.t, t, side="left"))
        if self.t[hi] == t:
            return hi, hi, 0.0
        lo = hi - 1
        return lo, hi, float((t - self.t[lo]) / (self.t[hi] - self.t[lo]))

    def pose(self, t: float, edge_tol_s: float = 0.0) -> tuple[np.ndarray, np.ndarray, float] | None:
        """(pos_enu, R_world_ego, horizontal speed) at time t, or None outside coverage.

        Within edge_tol_s past either end the end pose is held (no motion extrapolation).
        """
        b = self.bracket(t, edge_tol_s)
        if b is None:
            return None
        lo, hi, a = b
        pos = (1 - a) * self.pos[lo] + a * self.pos[hi]
        R_wl = self._R[lo] if lo == hi else quat_xyzw_to_rot(slerp(self.quat[lo], self.quat[hi], a))
        speed = (1 - a) * self._speed[lo] + a * self._speed[hi]
        return pos, R_wl @ self.R_lidar_ego, float(speed)

    def gap_exceeded(self, t_a: float, t_b: float, max_gap_s: float) -> bool:
        """True if any pose interval overlapping [t_a, t_b] is longer than max_gap_s."""
        if len(self.t) < 2:
            return False
        lo = max(0, int(np.searchsorted(self.t, t_a, side="right")) - 1)
        hi = min(len(self.t) - 1, int(np.searchsorted(self.t, t_b, side="left")))
        if hi <= lo:
            return False
        return bool(np.any(np.diff(self.t[lo : hi + 1]) > max_gap_s))


def load_trajectory(path: str | Path, R_lidar_ego: np.ndarray) -> Trajectory:
    path = Path(path)
    if not path.is_file():
        raise SpectraFormatError(f"missing trajectory {path}")
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 8:
            raise SpectraFormatError(f"traj.txt: expected 8 columns, got {len(parts)}: {s!r}")
        try:
            rows.append([float(v) for v in parts[:8]])
        except ValueError as exc:
            raise SpectraFormatError(f"traj.txt: non-numeric row {s!r}") from exc
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    return Trajectory(arr[:, 0], arr[:, 1:4], arr[:, 4:8], np.asarray(R_lidar_ego, dtype=np.float64))


def ego_relative(p0: np.ndarray, R0: np.ndarray, p: np.ndarray) -> np.ndarray:
    """World point p in the GVD ego frame at (p0, R_world_ego=R0): (x right, y fwd, z up)."""
    return R0.T @ (np.asarray(p, dtype=np.float64) - np.asarray(p0, dtype=np.float64))


def ego_heading(R_world_ego: np.ndarray) -> float:
    """ENU heading of the ego forward axis (CCW from East), rad."""
    f = R_world_ego[:, 1]
    return math.atan2(float(f[1]), float(f[0]))


def planar_ego_basis(R_world_ego: np.ndarray) -> np.ndarray | None:
    """Columns: horizontal right, horizontal forward, ENU up (the #381 planar ego frame).

    #381 world_to_ego uses the ground-projected heading, so plan x/y are horizontal even
    when the camera is pitched (SPECTRA: ~6-9 deg down on the sample).
    """
    f = R_world_ego[:, 1]
    fx, fy = float(f[0]), float(f[1])
    n = math.hypot(fx, fy)
    if n < 1e-6:
        return None
    fx, fy = fx / n, fy / n
    return np.array([[fy, fx, 0.0], [-fx, fy, 0.0], [0.0, 0.0, 1.0]])


def plan_targets(
    traj: Trajectory,
    t0: float,
    horizons_s: Sequence[float] = PLAN_T_IDXS,
    *,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
    edge_tol_s: float = 0.0,
) -> dict[str, np.ndarray]:
    """#381-compatible future ego-pose targets at t0.

    Returns plan float32 (K, 4) [x, y, yaw, speed], plan_mask float32 (K,),
    plan_xyz float32 (K, 3), plan_horizons_s float64 (K,). Masked rows are exactly 0.
    """
    hs = np.asarray(horizons_s, dtype=np.float64).reshape(-1)
    k = int(hs.shape[0])
    plan = np.zeros((k, 4), dtype=np.float32)
    xyz = np.zeros((k, 3), dtype=np.float32)
    mask = np.zeros((k,), dtype=np.float32)
    out = {"plan": plan, "plan_mask": mask, "plan_xyz": xyz, "plan_horizons_s": hs}
    at0 = traj.pose(t0, edge_tol_s)
    if at0 is None:
        return out
    p0, R0, _ = at0
    B0 = planar_ego_basis(R0)
    if B0 is None:
        return out
    h0 = ego_heading(R0)
    t_end = float(traj.t[-1]) + edge_tol_s
    for i, h in enumerate(hs):
        if h < 0:
            continue
        tt = t0 + float(h)
        if tt > t_end + 1e-9:
            continue
        if traj.gap_exceeded(t0, tt, max_gap_s):
            continue
        got = traj.pose(tt, edge_tol_s)
        if got is None:
            continue
        p, R, sp = got
        if float(h) == 0.0:
            plan[i] = (0.0, 0.0, 0.0, sp)
        else:
            e = ego_relative(p0, B0, p)
            plan[i] = (e[0], e[1], wrap_yaw(ego_heading(R) - h0), sp)
            xyz[i] = e
        mask[i] = 1.0
    bad = ~np.all(np.isfinite(plan), axis=1) | ~np.all(np.isfinite(xyz), axis=1)
    if np.any(bad):
        plan[bad] = 0.0
        xyz[bad] = 0.0
        mask[bad] = 0.0
    return out


# ----------------------------------------------------------------------------- sequence
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@dataclass
class FrameRecord:
    stem: str
    t_s: float
    left_file: str | None
    right_file: str | None
    has_depth: bool
    depth_status: str | None
    valid: bool
    invalid_reasons: list[str]
    plan_complete: bool


class SpectraSequence:
    """One unpacked SPECTRA sequence. Iterating yields valid frames (all with include_invalid=True)."""

    def __init__(
        self,
        root: str | Path,
        *,
        rectify: bool = True,
        include_invalid: bool = False,
        horizons_s: Sequence[float] = PLAN_T_IDXS,
        max_gap_s: float = DEFAULT_MAX_GAP_S,
        pose_edge_tol_s: float | None = None,
        support_tau_px: float = 8.0,
        require_complete_plan: bool = False,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise SpectraFormatError(f"sequence dir not found: {self.root}")
        self.calib = load_calib(self.root)
        self.rectify = bool(rectify)
        if self.rectify and cv2 is None:
            raise SpectraFormatError("rectify=True needs OpenCV; construct with rectify=False for raw RGB")
        self.include_invalid = bool(include_invalid)
        self.horizons_s = tuple(float(h) for h in horizons_s)
        self.max_gap_s = float(max_gap_s)
        self.support_tau_px = float(support_tau_px)
        self.require_complete_plan = bool(require_complete_plan)
        self.traj = load_trajectory(self.root / "lidar_ins" / "traj.txt", self.calib.R_lidar_ego())
        if pose_edge_tol_s is None:
            dts = np.diff(self.traj.t)
            pose_edge_tol_s = float(np.median(dts)) if len(dts) else 0.0
        self.pose_edge_tol_s = float(pose_edge_tol_s)
        self.frames_meta = {r["stem"]: r for r in _read_csv(self.root / "depth" / "frames.csv") if r.get("stem")}
        self.records = self._index()

    def _depth_path(self, layer: str, stem: str) -> Path:
        return self.root / "depth" / layer / f"{stem}.png"

    def _index(self) -> list[FrameRecord]:
        pairs = _read_csv(self.root / "pairs.csv")
        entries: list[tuple[str, str | None, str | None]] = []
        if pairs:
            for r in pairs:
                stem = (r.get("stem") or "").strip()
                if stem:
                    entries.append((stem, r.get("left_file") or f"{stem}.png", r.get("right_file") or None))
        else:
            entries = [(p.stem, p.name, None) for p in sorted((self.root / "rgb" / "left").glob("*.png"))]
        entries.sort(key=lambda e: e[0])
        recs = []
        for stem, lf, rf in entries:
            try:
                t_s = int(stem) / 1e9
            except ValueError as exc:
                raise SpectraFormatError(f"bad frame stem {stem!r}") from exc
            has_dense = self._depth_path("dense", stem).is_file()
            has_depth = all(self._depth_path(ly, stem).is_file() for ly in ("dense", "support", "moving"))
            meta = self.frames_meta.get(stem)
            status = meta.get("status") if meta else None
            reasons: list[str] = []
            if not has_depth:
                reasons.append(REASON_MISSING_DEPTH)
            elif status is not None and status.strip().lower() != "ok":
                reasons.append(REASON_STATUS)
            if has_dense and self._depth_path("support", stem).is_file() and REASON_STATUS not in reasons:
                # same definition as load(): valid_depth = finite dense & support < 255
                dense_raw = _read_png(self._depth_path("dense", stem))
                support_raw = _read_png(self._depth_path("support", stem))
                decode_depth(dense_raw)
                if dense_raw.shape != support_raw.shape or not np.any((dense_raw > 0) & (support_raw < 255)):
                    reasons.append(REASON_EMPTY_DEPTH)
            pose_ok = self.traj.pose(t_s, self.pose_edge_tol_s) is not None
            if not pose_ok:
                reasons.append(REASON_MISSING_POSE)
            complete = False
            if pose_ok:
                pm = plan_targets(self.traj, t_s, self.horizons_s, max_gap_s=self.max_gap_s,
                                  edge_tol_s=self.pose_edge_tol_s)["plan_mask"]
                complete = bool(np.all(pm >= 0.5))
                if not complete and self.require_complete_plan:
                    reasons.append(REASON_INCOMPLETE_PLAN)
            recs.append(FrameRecord(stem, t_s, lf, rf, has_depth, status, not reasons, reasons, complete))
        return recs

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for r in self.records:
            for why in r.invalid_reasons:
                counts[why] = counts.get(why, 0) + 1
        return {
            "pairs": len(self.records),
            "valid": sum(r.valid for r in self.records),
            "invalid": sum(not r.valid for r in self.records),
            "reasons": counts,
            "plan_complete": sum(r.plan_complete for r in self.records),
        }

    def __len__(self) -> int:
        return len(self.records) if self.include_invalid else sum(r.valid for r in self.records)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for r in self.records:
            if r.valid or self.include_invalid:
                yield self.load(r.stem)

    def record(self, stem: str) -> FrameRecord:
        for r in self.records:
            if r.stem == stem:
                return r
        raise KeyError(stem)

    def load(self, stem: str) -> dict[str, Any]:
        rec = self.record(stem)
        out: dict[str, Any] = {
            "stem": stem, "t_s": rec.t_s, "valid": rec.valid, "invalid_reasons": list(rec.invalid_reasons),
            "plan_complete": rec.plan_complete, "depth_status": rec.depth_status,
            "rgb": None, "rgb_rectified": False, "depth": None, "depth_cm": None, "depth_sparse": None,
            "support_dist": None, "measured_mask": None, "valid_depth_mask": None, "support_weight": None,
            "moving_mask": None, "static_mask": None, "K": self.calib.K_rect,
        }
        if rec.left_file:
            p = self.root / "rgb" / "left" / rec.left_file
            if p.is_file():
                img = _read_png(p)
                if img.ndim == 3 and img.shape[2] == 3 and cv2 is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if self.rectify:
                    img = rectify_rgb(img, self.calib, "left")
                    out["rgb_rectified"] = True
                out["rgb"] = img
        if rec.has_depth:
            dense = decode_depth(_read_png(self._depth_path("dense", stem)))
            sup = decode_support(_read_png(self._depth_path("support", stem)), self.support_tau_px)
            moving = decode_moving(_read_png(self._depth_path("moving", stem)))
            valid_depth = np.isfinite(dense) & sup["support_valid_mask"]
            out.update(sup)
            out["depth"] = dense
            out["depth_cm"] = depth_m_to_gvd_cm(np.where(valid_depth, dense, np.nan))
            out["valid_depth_mask"] = valid_depth
            out["moving_mask"] = moving
            out["static_mask"] = valid_depth & ~moving
            sp = self._depth_path("sparse", stem)
            out["depth_sparse"] = decode_depth(_read_png(sp)) if sp.is_file() else None
        pt = plan_targets(self.traj, rec.t_s, self.horizons_s, max_gap_s=self.max_gap_s, edge_tol_s=self.pose_edge_tol_s)
        out.update(pt)
        out["plan_xy"] = pt["plan"][:, :2]
        out["plan_yaw"] = pt["plan"][:, 2]
        out["plan_speed"] = pt["plan"][:, 3]
        pose = self.traj.pose(rec.t_s, self.pose_edge_tol_s)
        out["ego_pose_enu"] = None if pose is None else {"pos": pose[0], "R_world_ego": pose[1], "speed": pose[2]}
        return out


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - manual smoke CLI
    import argparse

    ap = argparse.ArgumentParser(description="SPECTRA -> GVD adapter summary (opt-in).")
    ap.add_argument("sequence_dir")
    ap.add_argument("--include-invalid", action="store_true")
    a = ap.parse_args(argv)
    seq = SpectraSequence(a.sequence_dir, include_invalid=a.include_invalid)
    print(json.dumps(seq.summary(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
