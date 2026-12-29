"""Reality View spot/clip conditioning bundle saver & loader.

Stores a compact, integrity-verified conditioning bundle (``payload.npz`` +
``manifest.json``) for a saved Reality View spot or clip so a larger offline
diffusion model can re-render that spot later.

Conditioning payload contents:
- Raw 3D points (XYZ + optional RGB, confidence, semantics, per-point timestamps)
- 15 s rolling BEV memory (temporal BEV feature/occupancy grid, timestamps, SE(3) poses)
- Depth / support / pose conditioning (per-camera depth maps, support masks,
  spot ego pose, optional pose trajectory & ground plane)
- Per-camera intrinsics (3x3 K) and extrinsics (4x4 SE(3)) with explicit
  coordinate convention tagging

Guarantees:
- Pure stdlib + NumPy (zero torch/cv2/beamngpy/safety-path imports, 0 VRAM).
- Lossless bit-exact round-trip for every tensor and metadata field.
- Zip-bomb & budget protection: enforces ``max_bundle_bytes`` (on-disk) and
  ``max_uncompressed_bytes`` (in-memory) on both save and load. On load the
  ``payload.npz`` members are streamed through a bounded reader whose budget is
  derived only from the caller cap (never from ``manifest.json``), so neither a
  lying manifest nor a forged zip header can force decompression past the cap.
- Atomic writes (temp file + fsync + ``os.replace``); failed or over-cap saves
  leave no partial bundle behind.
- SHA-256 integrity verification for ``payload.npz`` and every individual array;
  ``allow_pickle`` disabled on load; rejects path traversal and sim-GT metadata keys.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

BUNDLE_SCHEMA_VERSION = 1
DEFAULT_COORDINATE_FRAME = "gvd_ego_v1"
DEFAULT_EXTRINSIC_CONVENTION = "T_ego_from_cam"
DEFAULT_NPZ_FILENAME = "payload.npz"
DEFAULT_MANIFEST_FILENAME = "manifest.json"
DEFAULT_BEV_WINDOW_S = 15.0
DEFAULT_MAX_POINTS = 500_000
DEFAULT_MAX_BUNDLE_BYTES = 64 * 1024 * 1024        # 64 MiB on-disk per spot
DEFAULT_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB in-memory safety cap
DEFAULT_MAX_MANIFEST_BYTES = 4 * 1024 * 1024        # 4 MiB manifest cap
# Per .npy member slack for the .npy preamble/header on top of the array bytes.
_NPY_MEMBER_SLACK_BYTES = 4096
_STREAM_CHUNK_BYTES = 64 * 1024

CANONICAL_8_CAMS: tuple[str, ...] = (
    "narrow",
    "main",
    "wide",
    "pillarL",
    "pillarR",
    "repeatL",
    "repeatR",
    "rear",
)

_FORBIDDEN_GT_KEYS: frozenset[str] = frozenset(
    {
        "depth_gt",
        "gt_depth",
        "sim_depth",
        "aux_depth",
        "sem_gt",
        "gt_sem",
        "path_world",
        "debug_gt",
    }
)

_VALID_EXTRINSIC_CONVENTIONS: frozenset[str] = frozenset(
    {"T_ego_from_cam", "T_cam_from_ego"}
)


class BundleError(ValueError):
    """Base error for Reality View conditioning bundle operations."""


class BundleSchemaError(BundleError):
    """Raised when bundle inputs, shapes, dtypes, or metadata violate the schema."""


class BundleSizeCapError(BundleError):
    """Raised when a bundle exceeds on-disk or uncompressed memory size caps."""


class BundleIntegrityError(BundleError):
    """Raised when checksums, filenames, or manifest/payload contents fail verification."""


@dataclass(frozen=True)
class CameraCalibration:
    """Single camera intrinsics, extrinsics, and image geometry."""

    name: str
    width: int
    height: int
    intrinsics: np.ndarray  # (3, 3) finite float32/float64
    extrinsics: np.ndarray  # (4, 4) finite float32/float64
    distortion: tuple[float, ...] = ()
    fov_deg: float | None = None
    extrinsic_convention: str = DEFAULT_EXTRINSIC_CONVENTION


@dataclass(frozen=True)
class PointCloud3D:
    """Raw 3D point cloud in ego frame with optional per-point attributes."""

    xyz: np.ndarray  # (N, 3) finite float32/float64
    rgb: np.ndarray | None = None  # (N, 3) uint8 or float32
    confidence: np.ndarray | None = None  # (N,) finite float16/float32/float64 in [0, 1]
    semantics: np.ndarray | None = None  # (N,) integer class ids
    timestamps_s: np.ndarray | None = None  # (N,) finite float64


@dataclass(frozen=True)
class BevMemory15s:
    """Rolling temporal BEV memory (default <= 15.0 s window)."""

    grid: np.ndarray  # (T, C, H, W) finite numeric
    timestamps_s: np.ndarray  # (T,) non-decreasing finite float64
    ego_poses_4x4: np.ndarray  # (T, 4, 4) finite float32/float64
    bounds_m: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    resolution_m: float
    window_s: float = DEFAULT_BEV_WINDOW_S
    channel_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConditioningMaps:
    """Per-camera depth/support maps and ego pose/ground conditioning."""

    depth_maps: dict[str, np.ndarray]  # cam_name -> (H, W) finite non-negative float
    support_masks: dict[str, np.ndarray]  # cam_name -> (H, W) bool/uint8/float
    ego_pose_4x4: np.ndarray  # (4, 4) finite float32/float64
    pose_trajectory_4x4: np.ndarray | None = None  # (M, 4, 4) finite float32/float64
    pose_timestamps_s: np.ndarray | None = None  # (M,) non-decreasing finite float64
    ground_plane: np.ndarray | None = None  # (4,) finite (a, b, c, d), ||(a,b,c)|| > 0


@dataclass(frozen=True)
class RvBundle:
    """Complete Reality View spot/clip conditioning bundle."""

    bundle_id: str
    clip_id: str
    spot_timestamp_s: float
    points: PointCloud3D
    bev_memory: BevMemory15s
    conditioning: ConditioningMaps
    cameras: tuple[CameraCalibration, ...]
    coordinate_frame: str = DEFAULT_COORDINATE_FRAME
    extra_meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require_non_empty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise BundleSchemaError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _require_int(val: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise BundleSchemaError(f"{name} must be an int >= {minimum}, got {val!r}")
    return int(val)


def _require_finite_float(
    val: Any,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool):
        raise BundleSchemaError(f"{name} must be a finite float, got {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise BundleSchemaError(f"{name} must be a finite float, got {val!r}") from exc
    if not math.isfinite(f):
        raise BundleSchemaError(f"{name} must be finite, got {val!r}")
    if strictly_positive and f <= 0.0:
        raise BundleSchemaError(f"{name} must be > 0, got {val!r}")
    if minimum is not None and f < minimum:
        raise BundleSchemaError(f"{name} must be >= {minimum}, got {val!r}")
    return f


def _require_ndarray(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape_tail: tuple[int, ...] | None = None,
    exact_shape: tuple[int, ...] | None = None,
    allowed_kinds: str = "fiub",
    require_finite: bool = True,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise BundleSchemaError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype.kind == "O" or arr.dtype.kind not in allowed_kinds:
        raise BundleSchemaError(
            f"{name} has unsupported dtype {arr.dtype!r} (allowed kinds: {allowed_kinds!r})"
        )
    if ndim is not None and arr.ndim != ndim:
        raise BundleSchemaError(f"{name} must have ndim={ndim}, got shape {arr.shape}")
    if exact_shape is not None and arr.shape != exact_shape:
        raise BundleSchemaError(f"{name} must have shape {exact_shape}, got {arr.shape}")
    if shape_tail is not None:
        if arr.ndim < len(shape_tail) or arr.shape[-len(shape_tail) :] != shape_tail:
            raise BundleSchemaError(
                f"{name} must end with shape {shape_tail}, got {arr.shape}"
            )
    if require_finite and arr.dtype.kind == "f" and arr.size > 0:
        if not bool(np.all(np.isfinite(arr))):
            raise BundleSchemaError(f"{name} contains NaN or Inf values")
    return arr


def _is_forbidden_gt_key(key: str) -> bool:
    low = key.strip().lower()
    return (
        low in _FORBIDDEN_GT_KEYS
        or low.startswith("gt_")
        or low.endswith("_gt")
        or "sim_depth" in low
    )


def _validate_extra_meta(meta: Any, path: str = "extra_meta") -> dict[str, Any]:
    if not isinstance(meta, Mapping):
        raise BundleSchemaError(f"{path} must be a mapping, got {type(meta).__name__}")

    def _walk(obj: Any, loc: str) -> Any:
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise BundleSchemaError(f"{loc} contains non-finite float {obj!r}")
            return obj
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if not isinstance(k, str):
                    raise BundleSchemaError(f"{loc} keys must be strings, got {k!r}")
                if _is_forbidden_gt_key(k):
                    raise BundleSchemaError(
                        f"{loc}.{k} uses forbidden sim-GT key {k!r}; RV bundles are vision-only"
                    )
                out[k] = _walk(v, f"{loc}.{k}")
            return out
        if isinstance(obj, (list, tuple)):
            return [_walk(v, f"{loc}[{i}]") for i, v in enumerate(obj)]
        raise BundleSchemaError(
            f"{loc} contains non-JSON-serializable type {type(obj).__name__}"
        )

    return _walk(meta, path)


def _require_safe_filename(name: Any, field_name: str) -> str:
    s = _require_non_empty_str(name, field_name)
    if (
        "/" in s
        or "\\" in s
        or ".." in s
        or Path(s).is_absolute()
        or Path(s).name != s
    ):
        raise BundleIntegrityError(f"unsafe {field_name}: {s!r}")
    return s


def _array_sha256(arr: np.ndarray) -> str:
    c_arr = np.ascontiguousarray(arr)
    return hashlib.sha256(c_arr.tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_camera(cam: CameraCalibration) -> None:
    if not isinstance(cam, CameraCalibration):
        raise BundleSchemaError(f"camera must be CameraCalibration, got {type(cam).__name__}")
    _require_non_empty_str(cam.name, "camera.name")
    if cam.name != cam.name.strip():
        raise BundleSchemaError(
            f"camera.name must not have leading/trailing whitespace: {cam.name!r}"
        )
    if "/" in cam.name or "\\" in cam.name or ".." in cam.name:
        raise BundleSchemaError(f"camera.name contains invalid path characters: {cam.name!r}")
    _require_int(cam.width, f"camera[{cam.name}].width", minimum=1)
    _require_int(cam.height, f"camera[{cam.name}].height", minimum=1)
    k = _require_ndarray(
        cam.intrinsics,
        f"camera[{cam.name}].intrinsics",
        exact_shape=(3, 3),
        allowed_kinds="f",
    )
    if float(k[0, 0]) <= 0.0 or float(k[1, 1]) <= 0.0:
        raise BundleSchemaError(
            f"camera[{cam.name}].intrinsics focal lengths fx, fy must be > 0"
        )
    _require_ndarray(
        cam.extrinsics,
        f"camera[{cam.name}].extrinsics",
        exact_shape=(4, 4),
        allowed_kinds="f",
    )
    if cam.extrinsic_convention not in _VALID_EXTRINSIC_CONVENTIONS:
        raise BundleSchemaError(
            f"camera[{cam.name}].extrinsic_convention must be one of "
            f"{sorted(_VALID_EXTRINSIC_CONVENTIONS)}, got {cam.extrinsic_convention!r}"
        )
    for i, d in enumerate(cam.distortion):
        _require_finite_float(d, f"camera[{cam.name}].distortion[{i}]")
    if cam.fov_deg is not None:
        fov = _require_finite_float(
            cam.fov_deg, f"camera[{cam.name}].fov_deg", strictly_positive=True
        )
        if fov >= 180.0:
            raise BundleSchemaError(f"camera[{cam.name}].fov_deg must be < 180, got {fov}")


def _validate_points(pts: PointCloud3D, *, max_points: int = DEFAULT_MAX_POINTS) -> None:
    max_points = _require_int(max_points, "max_points", minimum=0)
    if not isinstance(pts, PointCloud3D):
        raise BundleSchemaError(f"points must be PointCloud3D, got {type(pts).__name__}")
    xyz = _require_ndarray(pts.xyz, "points.xyz", ndim=2, shape_tail=(3,), allowed_kinds="f")
    n = int(xyz.shape[0])
    if n > max_points:
        raise BundleSchemaError(f"points.xyz has {n} points, exceeds max_points={max_points}")
    if pts.rgb is not None:
        _require_ndarray(
            pts.rgb, "points.rgb", exact_shape=(n, 3), allowed_kinds="uf"
        )
    if pts.confidence is not None:
        conf = _require_ndarray(
            pts.confidence, "points.confidence", exact_shape=(n,), allowed_kinds="f"
        )
        if n > 0 and (float(np.min(conf)) < 0.0 or float(np.max(conf)) > 1.0):
            raise BundleSchemaError("points.confidence values must lie in [0, 1]")
    if pts.semantics is not None:
        _require_ndarray(
            pts.semantics, "points.semantics", exact_shape=(n,), allowed_kinds="iu"
        )
    if pts.timestamps_s is not None:
        _require_ndarray(
            pts.timestamps_s, "points.timestamps_s", exact_shape=(n,), allowed_kinds="f"
        )


def _validate_bev_memory(bev: BevMemory15s) -> None:
    if not isinstance(bev, BevMemory15s):
        raise BundleSchemaError(f"bev_memory must be BevMemory15s, got {type(bev).__name__}")
    grid = _require_ndarray(bev.grid, "bev_memory.grid", ndim=4, allowed_kinds="fiub")
    t, c, h, w = (int(x) for x in grid.shape)
    if t < 1 or c < 1 or h < 1 or w < 1:
        raise BundleSchemaError(f"bev_memory.grid must have positive dims, got {grid.shape}")
    ts = _require_ndarray(
        bev.timestamps_s, "bev_memory.timestamps_s", exact_shape=(t,), allowed_kinds="f"
    )
    if t > 1 and bool(np.any(ts[1:] < ts[:-1])):
        raise BundleSchemaError("bev_memory.timestamps_s must be non-decreasing")
    window_s = _require_finite_float(
        bev.window_s, "bev_memory.window_s", strictly_positive=True
    )
    span_s = 0.0
    if t > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            span_s = float(ts[-1] - ts[0])
    # A non-finite span means the finite endpoints overflowed float64 -> definitely > window.
    if not math.isfinite(span_s) or span_s > window_s + 1e-6:
        raise BundleSchemaError(
            f"bev_memory span {span_s:.3f}s exceeds configured window_s={window_s:.3f}s; "
            f"call trim_bev_memory_to_window() first"
        )
    _require_ndarray(
        bev.ego_poses_4x4,
        "bev_memory.ego_poses_4x4",
        exact_shape=(t, 4, 4),
        allowed_kinds="f",
    )
    if len(bev.bounds_m) != 4:
        raise BundleSchemaError("bev_memory.bounds_m must be a 4-tuple (x_min, x_max, y_min, y_max)")
    x_min, x_max, y_min, y_max = (
        _require_finite_float(v, f"bev_memory.bounds_m[{i}]")
        for i, v in enumerate(bev.bounds_m)
    )
    if not (x_min < x_max and y_min < y_max):
        raise BundleSchemaError(
            f"bev_memory.bounds_m must satisfy x_min < x_max and y_min < y_max, got {bev.bounds_m}"
        )
    _require_finite_float(
        bev.resolution_m, "bev_memory.resolution_m", strictly_positive=True
    )
    if bev.channel_names:
        if len(bev.channel_names) != c:
            raise BundleSchemaError(
                f"bev_memory.channel_names length {len(bev.channel_names)} != channels {c}"
            )
        for i, nm in enumerate(bev.channel_names):
            _require_non_empty_str(nm, f"bev_memory.channel_names[{i}]")


def _validate_conditioning(
    cond: ConditioningMaps,
    cam_by_name: Mapping[str, CameraCalibration],
) -> None:
    if not isinstance(cond, ConditioningMaps):
        raise BundleSchemaError(
            f"conditioning must be ConditioningMaps, got {type(cond).__name__}"
        )
    if not isinstance(cond.depth_maps, Mapping):
        raise BundleSchemaError("conditioning.depth_maps must be a mapping")
    if not isinstance(cond.support_masks, Mapping):
        raise BundleSchemaError("conditioning.support_masks must be a mapping")

    for cam_name, dmap in cond.depth_maps.items():
        if cam_name not in cam_by_name:
            raise BundleSchemaError(
                f"conditioning.depth_maps references unknown camera {cam_name!r}"
            )
        cam = cam_by_name[cam_name]
        arr = _require_ndarray(
            dmap,
            f"conditioning.depth_maps[{cam_name}]",
            exact_shape=(cam.height, cam.width),
            allowed_kinds="f",
        )
        if arr.size > 0 and float(np.min(arr)) < 0.0:
            raise BundleSchemaError(
                f"conditioning.depth_maps[{cam_name}] contains negative depth values"
            )

    for cam_name, smask in cond.support_masks.items():
        if cam_name not in cam_by_name:
            raise BundleSchemaError(
                f"conditioning.support_masks references unknown camera {cam_name!r}"
            )
        cam = cam_by_name[cam_name]
        _require_ndarray(
            smask,
            f"conditioning.support_masks[{cam_name}]",
            exact_shape=(cam.height, cam.width),
            allowed_kinds="buf",
        )

    _require_ndarray(
        cond.ego_pose_4x4,
        "conditioning.ego_pose_4x4",
        exact_shape=(4, 4),
        allowed_kinds="f",
    )

    if (cond.pose_trajectory_4x4 is None) != (cond.pose_timestamps_s is None):
        raise BundleSchemaError(
            "conditioning.pose_trajectory_4x4 and pose_timestamps_s must both be set or both be None"
        )
    if cond.pose_trajectory_4x4 is not None and cond.pose_timestamps_s is not None:
        traj = _require_ndarray(
            cond.pose_trajectory_4x4,
            "conditioning.pose_trajectory_4x4",
            ndim=3,
            shape_tail=(4, 4),
            allowed_kinds="f",
        )
        m = int(traj.shape[0])
        if m < 1:
            raise BundleSchemaError("conditioning.pose_trajectory_4x4 must have M >= 1")
        pts = _require_ndarray(
            cond.pose_timestamps_s,
            "conditioning.pose_timestamps_s",
            exact_shape=(m,),
            allowed_kinds="f",
        )
        if m > 1 and bool(np.any(pts[1:] < pts[:-1])):
            raise BundleSchemaError("conditioning.pose_timestamps_s must be non-decreasing")

    if cond.ground_plane is not None:
        gp = _require_ndarray(
            cond.ground_plane,
            "conditioning.ground_plane",
            exact_shape=(4,),
            allowed_kinds="f",
        )
        # Overflow-safe norm: scale by max|.| before squaring (1e200 components).
        normal = np.abs(np.asarray(gp[:3], dtype=np.float64))
        max_abs = float(np.max(normal))
        normal_norm = max_abs * float(np.linalg.norm(normal / max_abs)) if max_abs > 0.0 else 0.0
        if normal_norm <= 1e-6:
            raise BundleSchemaError(
                "conditioning.ground_plane normal (a, b, c) must be non-zero"
            )


def validate_rv_bundle(
    bundle: RvBundle,
    *,
    max_points: int = DEFAULT_MAX_POINTS,
) -> dict[str, Any]:
    """Validate an ``RvBundle`` against the v1 schema and return clean ``extra_meta``."""
    max_points = _require_int(max_points, "max_points", minimum=0)
    if not isinstance(bundle, RvBundle):
        raise BundleSchemaError(f"bundle must be RvBundle, got {type(bundle).__name__}")
    _require_non_empty_str(bundle.bundle_id, "bundle.bundle_id")
    _require_non_empty_str(bundle.clip_id, "bundle.clip_id")
    _require_finite_float(bundle.spot_timestamp_s, "bundle.spot_timestamp_s")
    _require_non_empty_str(bundle.coordinate_frame, "bundle.coordinate_frame")

    if not bundle.cameras:
        raise BundleSchemaError("bundle.cameras must contain at least one CameraCalibration")
    cam_by_name: dict[str, CameraCalibration] = {}
    for cam in bundle.cameras:
        _validate_camera(cam)
        if cam.name in cam_by_name:
            raise BundleSchemaError(f"duplicate camera name {cam.name!r}")
        cam_by_name[cam.name] = cam

    _validate_points(bundle.points, max_points=max_points)
    _validate_bev_memory(bundle.bev_memory)
    _validate_conditioning(bundle.conditioning, cam_by_name)
    return _validate_extra_meta(bundle.extra_meta)


# ---------------------------------------------------------------------------
# Serialization mapping & helpers
# ---------------------------------------------------------------------------


def _bundle_to_arrays(bundle: RvBundle) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "points/xyz": np.ascontiguousarray(bundle.points.xyz),
        "bev/grid": np.ascontiguousarray(bundle.bev_memory.grid),
        "bev/timestamps_s": np.ascontiguousarray(bundle.bev_memory.timestamps_s),
        "bev/ego_poses_4x4": np.ascontiguousarray(bundle.bev_memory.ego_poses_4x4),
        "cond/ego_pose_4x4": np.ascontiguousarray(bundle.conditioning.ego_pose_4x4),
    }
    if bundle.points.rgb is not None:
        arrays["points/rgb"] = np.ascontiguousarray(bundle.points.rgb)
    if bundle.points.confidence is not None:
        arrays["points/confidence"] = np.ascontiguousarray(bundle.points.confidence)
    if bundle.points.semantics is not None:
        arrays["points/semantics"] = np.ascontiguousarray(bundle.points.semantics)
    if bundle.points.timestamps_s is not None:
        arrays["points/timestamps_s"] = np.ascontiguousarray(bundle.points.timestamps_s)

    for cam_name in sorted(bundle.conditioning.depth_maps):
        arrays[f"cond/depth/{cam_name}"] = np.ascontiguousarray(
            bundle.conditioning.depth_maps[cam_name]
        )
    for cam_name in sorted(bundle.conditioning.support_masks):
        arrays[f"cond/support/{cam_name}"] = np.ascontiguousarray(
            bundle.conditioning.support_masks[cam_name]
        )
    if bundle.conditioning.pose_trajectory_4x4 is not None:
        arrays["cond/pose_trajectory_4x4"] = np.ascontiguousarray(
            bundle.conditioning.pose_trajectory_4x4
        )
    if bundle.conditioning.pose_timestamps_s is not None:
        arrays["cond/pose_timestamps_s"] = np.ascontiguousarray(
            bundle.conditioning.pose_timestamps_s
        )
    if bundle.conditioning.ground_plane is not None:
        arrays["cond/ground_plane"] = np.ascontiguousarray(bundle.conditioning.ground_plane)

    for cam in bundle.cameras:
        arrays[f"cam/{cam.name}/intrinsics"] = np.ascontiguousarray(cam.intrinsics)
        arrays[f"cam/{cam.name}/extrinsics"] = np.ascontiguousarray(cam.extrinsics)

    return arrays


def estimate_bundle_bytes(bundle: RvBundle) -> dict[str, int]:
    """Return exact uncompressed tensor byte breakdown by bundle section."""
    arrays = _bundle_to_arrays(bundle)
    points_bytes = sum(a.nbytes for k, a in arrays.items() if k.startswith("points/"))
    bev_bytes = sum(a.nbytes for k, a in arrays.items() if k.startswith("bev/"))
    cond_bytes = sum(a.nbytes for k, a in arrays.items() if k.startswith("cond/"))
    cams_bytes = sum(a.nbytes for k, a in arrays.items() if k.startswith("cam/"))
    return {
        "points_bytes": int(points_bytes),
        "bev_memory_bytes": int(bev_bytes),
        "conditioning_bytes": int(cond_bytes),
        "cameras_bytes": int(cams_bytes),
        "total_uncompressed_bytes": int(points_bytes + bev_bytes + cond_bytes + cams_bytes),
    }


def trim_bev_memory_to_window(
    bev: BevMemory15s,
    *,
    window_s: float = DEFAULT_BEV_WINDOW_S,
) -> BevMemory15s:
    """Return a copy of ``bev`` sliced to the trailing ``window_s`` seconds."""
    win = _require_finite_float(window_s, "window_s", strictly_positive=True)
    ts = _require_ndarray(bev.timestamps_s, "bev.timestamps_s", ndim=1, allowed_kinds="f")
    if ts.shape[0] < 1:
        raise BundleSchemaError("bev.timestamps_s must be non-empty")
    if ts.shape[0] > 1 and bool(np.any(ts[1:] < ts[:-1])):
        raise BundleSchemaError("bev.timestamps_s must be non-decreasing")
    cutoff = float(ts[-1]) - win - 1e-9
    keep = ts >= cutoff
    if not bool(np.any(keep)):
        keep[-1] = True
    return BevMemory15s(
        grid=np.ascontiguousarray(bev.grid[keep]),
        timestamps_s=np.ascontiguousarray(ts[keep]),
        ego_poses_4x4=np.ascontiguousarray(bev.ego_poses_4x4[keep]),
        bounds_m=bev.bounds_m,
        resolution_m=bev.resolution_m,
        window_s=win,
        channel_names=bev.channel_names,
    )


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Save / Load / Inspect / Verify
# ---------------------------------------------------------------------------


def _commit_staged_manifest(
    tmp_manifest_path: Path, manifest_path: Path, raw_json: bytes
) -> None:
    """Atomically publish ``manifest.json``.

    The staged temp file is already fully written and fsynced; publishing goes
    through ``_atomic_write_bytes`` (temp file + fsync + ``os.replace``) so the
    manifest commit stays a single atomic replace.
    """
    tmp_manifest_path.unlink(missing_ok=True)
    _atomic_write_bytes(manifest_path, raw_json)


def save_rv_bundle(
    bundle: RvBundle,
    bundle_dir: str | Path,
    *,
    compressed: bool = True,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    max_points: int = DEFAULT_MAX_POINTS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate and atomically save ``bundle`` to ``bundle_dir`` (``.npz`` + ``manifest.json``).

    Enforces ``max_uncompressed_bytes`` before serialization and ``max_bundle_bytes``
    before committing files into ``bundle_dir``. On cap violation, no partial files
    are left behind.
    """
    cap_disk = _require_int(max_bundle_bytes, "max_bundle_bytes", minimum=1)
    cap_mem = _require_int(max_uncompressed_bytes, "max_uncompressed_bytes", minimum=1)
    max_points = _require_int(max_points, "max_points", minimum=0)
    clean_meta = validate_rv_bundle(bundle, max_points=max_points)

    out_dir = Path(bundle_dir)
    manifest_path = out_dir / DEFAULT_MANIFEST_FILENAME
    npz_path = out_dir / DEFAULT_NPZ_FILENAME
    if not overwrite and (manifest_path.exists() or npz_path.exists()):
        raise FileExistsError(
            f"bundle already exists at {out_dir}; pass overwrite=True to replace"
        )

    arrays = _bundle_to_arrays(bundle)
    uncompressed_bytes = sum(int(a.nbytes) for a in arrays.values())
    if uncompressed_bytes > cap_mem:
        raise BundleSizeCapError(
            f"bundle uncompressed size {uncompressed_bytes} B exceeds cap {cap_mem} B"
        )

    array_inventory: dict[str, dict[str, Any]] = {}
    for key in sorted(arrays):
        arr = arrays[key]
        array_inventory[key] = {
            "shape": [int(d) for d in arr.shape],
            "dtype": str(arr.dtype),
            "nbytes": int(arr.nbytes),
            "sha256": _array_sha256(arr),
        }

    dir_existed = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz_fd, tmp_npz_name = tempfile.mkstemp(
        prefix=".payload.", suffix=".npz.tmp", dir=str(out_dir)
    )
    tmp_npz_path = Path(tmp_npz_name)
    tmp_manifest_path: Path | None = None
    backup_npz_path: Path | None = None
    try:
        with os.fdopen(tmp_npz_fd, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())

        npz_bytes = int(tmp_npz_path.stat().st_size)
        npz_sha256 = _file_sha256(tmp_npz_path)

        manifest: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_id": bundle.bundle_id.strip(),
            "clip_id": bundle.clip_id.strip(),
            "spot_timestamp_s": float(bundle.spot_timestamp_s),
            "coordinate_frame": bundle.coordinate_frame.strip(),
            "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "compressed": bool(compressed),
            "npz_filename": DEFAULT_NPZ_FILENAME,
            "npz_bytes": npz_bytes,
            "npz_sha256": npz_sha256,
            "uncompressed_bytes": int(uncompressed_bytes),
            "size_cap_bytes": cap_disk,
            "bev_memory": {
                "bounds_m": [float(x) for x in bundle.bev_memory.bounds_m],
                "resolution_m": float(bundle.bev_memory.resolution_m),
                "window_s": float(bundle.bev_memory.window_s),
                "channel_names": list(bundle.bev_memory.channel_names),
            },
            "cameras": [
                {
                    "name": cam.name.strip(),
                    "width": int(cam.width),
                    "height": int(cam.height),
                    "distortion": [float(d) for d in cam.distortion],
                    "fov_deg": None if cam.fov_deg is None else float(cam.fov_deg),
                    "extrinsic_convention": cam.extrinsic_convention,
                }
                for cam in bundle.cameras
            ],
            "depth_cameras": sorted(bundle.conditioning.depth_maps.keys()),
            "support_cameras": sorted(bundle.conditioning.support_masks.keys()),
            "arrays": array_inventory,
            "extra_meta": clean_meta,
            "total_bytes": 0,
        }

        # Exact total_bytes fixed-point (manifest size depends on total_bytes digit count)
        raw_json = b""
        for _ in range(4):
            raw_json = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode(
                "utf-8"
            )
            new_total = npz_bytes + len(raw_json)
            if new_total == manifest["total_bytes"]:
                break
            manifest["total_bytes"] = new_total
        else:
            # Digit count still changing after 4 rounds cannot happen for sane sizes;
            # re-serialize once so the written JSON always matches total_bytes.
            manifest["total_bytes"] = npz_bytes + len(raw_json)
            raw_json = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode(
                "utf-8"
            )

        if manifest["total_bytes"] > cap_disk:
            raise BundleSizeCapError(
                f"bundle on-disk size {manifest['total_bytes']} B exceeds cap {cap_disk} B"
            )

        # Stage the manifest temp file too, so both files are fully written
        # before either published file is touched.
        tmp_man_fd, tmp_man_name = tempfile.mkstemp(
            prefix=".manifest.", suffix=".json.tmp", dir=str(out_dir)
        )
        tmp_manifest_path = Path(tmp_man_name)
        with os.fdopen(tmp_man_fd, "wb") as fh:
            fh.write(raw_json)
            fh.flush()
            os.fsync(fh.fileno())

        # Commit payload first, keeping the previous payload as a backup until the
        # new manifest is committed, so a failed commit rolls back to the old bundle.
        had_old_npz = npz_path.exists() or npz_path.is_symlink()
        if had_old_npz:
            bak_fd, bak_name = tempfile.mkstemp(
                prefix=f"{DEFAULT_NPZ_FILENAME}.bak.", suffix=".tmp", dir=str(out_dir)
            )
            os.close(bak_fd)
            backup_npz_path = Path(bak_name)
            os.replace(npz_path, backup_npz_path)
        npz_published = False
        try:
            os.replace(tmp_npz_path, npz_path)
            npz_published = True
            _commit_staged_manifest(tmp_manifest_path, manifest_path, raw_json)
        except BaseException:
            # Roll back payload to its previous state.
            if backup_npz_path is not None:
                try:
                    os.replace(backup_npz_path, npz_path)
                except BaseException as restore_exc:
                    # Keep the backup: it is the only remaining copy of the old payload.
                    # Applies to ANY restore failure (OSError, KeyboardInterrupt, ...).
                    kept_backup = backup_npz_path
                    backup_npz_path = None
                    if not isinstance(restore_exc, OSError):
                        restore_exc.add_note(
                            f"previous payload.npz preserved at backup {kept_backup}"
                        )
                        raise
                    raise BundleIntegrityError(
                        f"manifest commit failed and restoring the previous payload.npz failed "
                        f"({restore_exc}); the previous payload is preserved at {kept_backup}"
                    ) from restore_exc
                backup_npz_path = None
            else:
                try:
                    if npz_published or not had_old_npz:
                        npz_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        if backup_npz_path is not None:
            try:
                backup_npz_path.unlink(missing_ok=True)
            except OSError:
                pass
        return manifest
    except BaseException:
        for leftover in (tmp_npz_path, tmp_manifest_path, backup_npz_path):
            if leftover is not None:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
        if not dir_existed:
            try:
                out_dir.rmdir()
            except OSError:
                pass
        raise


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-RFC-8259 JSON constant {name!r} is not allowed")


def _require_manifest_key(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise BundleSchemaError(f"manifest missing required key {where}.{key}")
    return mapping[key]


def _require_manifest_str_list(val: Any, where: str) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise BundleSchemaError(f"{where} must be a list of strings, got {val!r}")
    return list(val)


def _validate_manifest_structure(manifest: dict[str, Any]) -> None:
    """Strictly type-check manifest fields used to reconstruct an ``RvBundle``.

    Never coerces (``null`` -> ``"None"``, ``true`` -> ``1``); raises
    ``BundleSchemaError`` instead of raw ``KeyError``/``TypeError``.
    """
    _require_non_empty_str(_require_manifest_key(manifest, "bundle_id", "manifest"), "manifest.bundle_id")
    _require_non_empty_str(_require_manifest_key(manifest, "clip_id", "manifest"), "manifest.clip_id")
    _require_finite_float(
        _require_manifest_key(manifest, "spot_timestamp_s", "manifest"), "manifest.spot_timestamp_s"
    )
    if "coordinate_frame" in manifest:
        _require_non_empty_str(manifest["coordinate_frame"], "manifest.coordinate_frame")
    if "compressed" in manifest and not isinstance(manifest["compressed"], bool):
        raise BundleSchemaError(f"manifest.compressed must be a bool, got {manifest['compressed']!r}")

    bev_meta = _require_manifest_key(manifest, "bev_memory", "manifest")
    if not isinstance(bev_meta, dict):
        raise BundleSchemaError("manifest.bev_memory must be an object")
    bounds_list = _require_manifest_key(bev_meta, "bounds_m", "manifest.bev_memory")
    if not isinstance(bounds_list, list) or len(bounds_list) != 4:
        raise BundleSchemaError("manifest.bev_memory.bounds_m must be a 4-element list")
    for i, v in enumerate(bounds_list):
        _require_finite_float(v, f"manifest.bev_memory.bounds_m[{i}]")
    _require_finite_float(
        _require_manifest_key(bev_meta, "resolution_m", "manifest.bev_memory"),
        "manifest.bev_memory.resolution_m",
        strictly_positive=True,
    )
    if "window_s" in bev_meta:
        _require_finite_float(bev_meta["window_s"], "manifest.bev_memory.window_s", strictly_positive=True)
    if "channel_names" in bev_meta:
        _require_manifest_str_list(bev_meta["channel_names"], "manifest.bev_memory.channel_names")

    cameras_meta = _require_manifest_key(manifest, "cameras", "manifest")
    if not isinstance(cameras_meta, list) or not cameras_meta:
        raise BundleSchemaError("manifest.cameras must be a non-empty list")
    for i, cinfo in enumerate(cameras_meta):
        where = f"manifest.cameras[{i}]"
        if not isinstance(cinfo, dict):
            raise BundleSchemaError(f"{where} must be an object")
        cname = _require_non_empty_str(_require_manifest_key(cinfo, "name", where), f"{where}.name")
        raw_name = cinfo["name"]
        if raw_name != raw_name.strip():
            raise BundleSchemaError(f"{where}.name must not have leading/trailing whitespace: {raw_name!r}")
        del cname
        _require_int(_require_manifest_key(cinfo, "width", where), f"{where}.width", minimum=1)
        _require_int(_require_manifest_key(cinfo, "height", where), f"{where}.height", minimum=1)
        if "distortion" in cinfo:
            dist = cinfo["distortion"]
            if not isinstance(dist, list):
                raise BundleSchemaError(f"{where}.distortion must be a list")
            for j, d in enumerate(dist):
                _require_finite_float(d, f"{where}.distortion[{j}]")
        if cinfo.get("fov_deg") is not None:
            _require_finite_float(cinfo["fov_deg"], f"{where}.fov_deg", strictly_positive=True)
        if "extrinsic_convention" in cinfo and not isinstance(cinfo["extrinsic_convention"], str):
            raise BundleSchemaError(f"{where}.extrinsic_convention must be a string")

    for key in ("depth_cameras", "support_cameras"):
        if key in manifest:
            _require_manifest_str_list(manifest[key], f"manifest.{key}")

    arrays_meta = _require_manifest_key(manifest, "arrays", "manifest")
    if not isinstance(arrays_meta, dict) or not arrays_meta:
        raise BundleSchemaError("manifest.arrays must be a non-empty object")
    for k, info in arrays_meta.items():
        if not isinstance(info, dict):
            raise BundleSchemaError(f"manifest.arrays[{k!r}] must be an object")
        shape = _require_manifest_key(info, "shape", f"manifest.arrays[{k!r}]")
        if not isinstance(shape, list):
            raise BundleSchemaError(f"manifest.arrays[{k!r}].shape must be a list")
        for d in shape:
            _require_int(d, f"manifest.arrays[{k!r}].shape[]", minimum=0)
        if not isinstance(_require_manifest_key(info, "dtype", f"manifest.arrays[{k!r}]"), str):
            raise BundleSchemaError(f"manifest.arrays[{k!r}].dtype must be a string")
        _require_int(
            _require_manifest_key(info, "nbytes", f"manifest.arrays[{k!r}]"),
            f"manifest.arrays[{k!r}].nbytes",
            minimum=0,
        )

    if "extra_meta" in manifest and not isinstance(manifest["extra_meta"], Mapping):
        raise BundleSchemaError(
            f"manifest.extra_meta must be an object, got {type(manifest['extra_meta']).__name__}"
        )


def inspect_rv_bundle_manifest(
    bundle_dir: str | Path,
    *,
    max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    """Read and validate ``manifest.json`` without decompressing ``payload.npz``."""
    cap_man = _require_int(max_manifest_bytes, "max_manifest_bytes", minimum=1)
    bdir = Path(bundle_dir)
    manifest_path = bdir / DEFAULT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"missing manifest.json at {manifest_path}")
    if manifest_path.resolve().parent != bdir.resolve():
        raise BundleIntegrityError(
            f"manifest.json escapes bundle directory via symlink: {manifest_path}"
        )
    man_size = int(manifest_path.stat().st_size)
    if man_size > cap_man:
        raise BundleSizeCapError(
            f"manifest.json size {man_size} B exceeds max_manifest_bytes={cap_man} B"
        )
    try:
        raw_text = manifest_path.read_bytes().decode("utf-8")
        manifest = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BundleIntegrityError(f"failed to parse manifest.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise BundleSchemaError("manifest.json root must be a JSON object")
    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool):
        raise BundleSchemaError(
            f"unsupported bundle schema_version {schema_version!r} (bool); "
            f"expected int {BUNDLE_SCHEMA_VERSION}"
        )
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise BundleSchemaError(
            f"unsupported bundle schema_version {manifest.get('schema_version')!r}; "
            f"expected {BUNDLE_SCHEMA_VERSION}"
        )
    _require_safe_filename(manifest.get("npz_filename"), "manifest.npz_filename")
    return manifest


_REQUIRED_ARRAY_KEYS: tuple[str, ...] = (
    "points/xyz",
    "bev/grid",
    "bev/timestamps_s",
    "bev/ego_poses_4x4",
    "cond/ego_pose_4x4",
)


def _read_npz_members_bounded(npz_path: Path, cap_mem: int) -> dict[str, np.ndarray]:
    """Decompress every ``payload.npz`` member through a budget derived ONLY from ``cap_mem``.

    The budget never trusts ``manifest.json``. Each member is streamed in chunks and
    the read stops as soon as the running decompressed total passes the budget, so a
    lying manifest or a forged zip header cannot make us materialize more than
    ``cap_mem`` (+ small per-member .npy header slack) bytes. Members are parsed with
    ``np.lib.format.read_array`` with pickle disabled.
    """
    members: dict[str, np.ndarray] = {}
    try:
        with zipfile.ZipFile(npz_path) as zf:
            infos = zf.infolist()
            budget = cap_mem + _NPY_MEMBER_SLACK_BYTES * max(1, len(infos))
            # Cheap header-only pre-check (zip central directory; no decompression).
            declared_total = 0
            seen: set[str] = set()
            for zi in infos:
                if zi.filename in seen:
                    raise BundleIntegrityError(f"duplicate member {zi.filename!r} in payload archive")
                seen.add(zi.filename)
                if not zi.filename.endswith(".npy"):
                    raise BundleIntegrityError(
                        f"unexpected non-.npy member {zi.filename!r} in payload archive"
                    )
                if zi.flag_bits & 0x1:
                    raise BundleIntegrityError(f"encrypted member {zi.filename!r} in payload archive")
                if zi.file_size > budget:
                    raise BundleSizeCapError(
                        f"zip member {zi.filename!r} declares {zi.file_size} B uncompressed, "
                        f"exceeds max_uncompressed_bytes={cap_mem} B"
                    )
                declared_total += int(zi.file_size)
            if declared_total > budget:
                raise BundleSizeCapError(
                    f"zip members declare {declared_total} B uncompressed, "
                    f"exceeds max_uncompressed_bytes={cap_mem} B"
                )

            streamed_total = 0
            for zi in infos:
                buf = io.BytesIO()
                with zf.open(zi, "r") as fh:
                    while True:
                        chunk = fh.read(_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        streamed_total += len(chunk)
                        if streamed_total > budget:
                            raise BundleSizeCapError(
                                f"decompressed payload exceeds max_uncompressed_bytes={cap_mem} B "
                                f"(bounded read stopped at {streamed_total} B)"
                            )
                        buf.write(chunk)
                buf.seek(0)
                arr = np.lib.format.read_array(buf, allow_pickle=False)
                if buf.read(1):
                    raise BundleIntegrityError(
                        f"trailing bytes after array in zip member {zi.filename!r}"
                    )
                arr = np.ascontiguousarray(arr)
                members[zi.filename[: -len(".npy")]] = arr
    except BundleError:
        raise
    except Exception as exc:
        raise BundleIntegrityError(f"failed to load payload archive {npz_path}: {exc}") from exc
    return members


def load_rv_bundle(
    bundle_dir: str | Path,
    *,
    verify_checksums: bool = True,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    max_points: int = DEFAULT_MAX_POINTS,
) -> RvBundle:
    """Load, size-check, and integrity-verify a saved Reality View conditioning bundle."""
    cap_disk = _require_int(max_bundle_bytes, "max_bundle_bytes", minimum=1)
    cap_mem = _require_int(max_uncompressed_bytes, "max_uncompressed_bytes", minimum=1)
    max_points = _require_int(max_points, "max_points", minimum=0)

    bdir = Path(bundle_dir)
    manifest = inspect_rv_bundle_manifest(bdir)
    npz_filename = _require_safe_filename(manifest["npz_filename"], "manifest.npz_filename")
    npz_path = (bdir / npz_filename).resolve()
    if npz_path.parent != bdir.resolve():
        raise BundleIntegrityError(f"npz_filename escapes bundle directory: {npz_filename!r}")
    if not npz_path.is_file():
        raise BundleIntegrityError(f"missing payload archive at {npz_path}")

    # On-disk cap (zip-bomb defense, part 1)
    actual_manifest_bytes = int((bdir / DEFAULT_MANIFEST_FILENAME).stat().st_size)
    actual_npz_bytes = int(npz_path.stat().st_size)
    actual_total_bytes = actual_manifest_bytes + actual_npz_bytes
    if actual_total_bytes > cap_disk:
        raise BundleSizeCapError(
            f"bundle on-disk size {actual_total_bytes} B exceeds max_bundle_bytes={cap_disk} B"
        )

    _validate_manifest_structure(manifest)

    declared_uncomp = _require_int(
        manifest.get("uncompressed_bytes"), "manifest.uncompressed_bytes", minimum=0
    )
    if declared_uncomp > cap_mem:
        raise BundleSizeCapError(
            f"manifest uncompressed_bytes {declared_uncomp} B exceeds max_uncompressed_bytes={cap_mem} B"
        )

    arrays_meta = manifest["arrays"]
    sum_declared_nbytes = 0
    for k, info in arrays_meta.items():
        sum_declared_nbytes += _require_int(info.get("nbytes"), f"arrays[{k}].nbytes", minimum=0)
    if sum_declared_nbytes > cap_mem:
        raise BundleSizeCapError(
            f"declared array bytes {sum_declared_nbytes} B exceeds max_uncompressed_bytes={cap_mem} B"
        )

    if verify_checksums:
        declared_npz_bytes = _require_int(manifest.get("npz_bytes"), "manifest.npz_bytes", minimum=0)
        if actual_npz_bytes != declared_npz_bytes:
            raise BundleIntegrityError(
                f"payload size mismatch: actual={actual_npz_bytes} B vs manifest={declared_npz_bytes} B"
            )
        actual_sha = _file_sha256(npz_path)
        if actual_sha != manifest.get("npz_sha256"):
            raise BundleIntegrityError(
                f"payload SHA-256 mismatch: actual={actual_sha} vs manifest={manifest.get('npz_sha256')}"
            )

    # Zip-bomb defense, part 2: bounded streaming decompression independent of the manifest.
    loaded_arrays = _read_npz_members_bounded(npz_path, cap_mem)
    archive_keys = set(loaded_arrays)
    expected_keys = set(arrays_meta.keys())
    if archive_keys != expected_keys:
        missing = sorted(expected_keys - archive_keys)
        extra = sorted(archive_keys - expected_keys)
        raise BundleIntegrityError(
            f"payload key mismatch: missing={missing}, extra={extra}"
        )
    actual_uncomp = 0
    for key in sorted(expected_keys):
        info = arrays_meta[key]
        arr = loaded_arrays[key]
        actual_uncomp += int(arr.nbytes)
        if actual_uncomp > cap_mem:
            raise BundleSizeCapError(
                f"decompressed bytes {actual_uncomp} B exceeds max_uncompressed_bytes={cap_mem} B"
            )
        if list(arr.shape) != list(info["shape"]):
            raise BundleIntegrityError(
                f"array {key!r} shape mismatch: {list(arr.shape)} vs {info['shape']}"
            )
        if str(arr.dtype) != str(info["dtype"]):
            raise BundleIntegrityError(
                f"array {key!r} dtype mismatch: {arr.dtype} vs {info['dtype']}"
            )
        if int(arr.nbytes) != int(info["nbytes"]):
            raise BundleIntegrityError(
                f"array {key!r} nbytes mismatch: {arr.nbytes} vs {info['nbytes']}"
            )
        if verify_checksums:
            arr_sha = _array_sha256(arr)
            if arr_sha != info.get("sha256"):
                raise BundleIntegrityError(
                    f"array {key!r} SHA-256 mismatch: {arr_sha} vs {info.get('sha256')}"
                )

    for req in _REQUIRED_ARRAY_KEYS:
        if req not in loaded_arrays:
            raise BundleIntegrityError(f"payload archive missing required array {req!r}")

    def _need(key: str) -> np.ndarray:
        if key not in loaded_arrays:
            raise BundleIntegrityError(f"payload archive missing array {key!r} referenced by manifest")
        return loaded_arrays[key]

    # Reconstruct typed dataclasses (manifest fields already strictly typed above)
    points = PointCloud3D(
        xyz=loaded_arrays["points/xyz"],
        rgb=loaded_arrays.get("points/rgb"),
        confidence=loaded_arrays.get("points/confidence"),
        semantics=loaded_arrays.get("points/semantics"),
        timestamps_s=loaded_arrays.get("points/timestamps_s"),
    )

    bev_meta = manifest["bev_memory"]
    bounds_list = bev_meta["bounds_m"]
    bev_memory = BevMemory15s(
        grid=loaded_arrays["bev/grid"],
        timestamps_s=loaded_arrays["bev/timestamps_s"],
        ego_poses_4x4=loaded_arrays["bev/ego_poses_4x4"],
        bounds_m=(
            float(bounds_list[0]),
            float(bounds_list[1]),
            float(bounds_list[2]),
            float(bounds_list[3]),
        ),
        resolution_m=float(bev_meta["resolution_m"]),
        window_s=float(bev_meta.get("window_s", DEFAULT_BEV_WINDOW_S)),
        channel_names=tuple(bev_meta.get("channel_names", ())),
    )

    cameras: list[CameraCalibration] = []
    for cinfo in manifest["cameras"]:
        cname = cinfo["name"]
        cameras.append(
            CameraCalibration(
                name=cname,
                width=cinfo["width"],
                height=cinfo["height"],
                intrinsics=_need(f"cam/{cname}/intrinsics"),
                extrinsics=_need(f"cam/{cname}/extrinsics"),
                distortion=tuple(float(x) for x in cinfo.get("distortion", ())),
                fov_deg=None if cinfo.get("fov_deg") is None else float(cinfo["fov_deg"]),
                extrinsic_convention=cinfo.get(
                    "extrinsic_convention", DEFAULT_EXTRINSIC_CONVENTION
                ),
            )
        )

    depth_maps = {
        cname: _need(f"cond/depth/{cname}") for cname in manifest.get("depth_cameras", [])
    }
    support_masks = {
        cname: _need(f"cond/support/{cname}") for cname in manifest.get("support_cameras", [])
    }
    conditioning = ConditioningMaps(
        depth_maps=depth_maps,
        support_masks=support_masks,
        ego_pose_4x4=loaded_arrays["cond/ego_pose_4x4"],
        pose_trajectory_4x4=loaded_arrays.get("cond/pose_trajectory_4x4"),
        pose_timestamps_s=loaded_arrays.get("cond/pose_timestamps_s"),
        ground_plane=loaded_arrays.get("cond/ground_plane"),
    )

    bundle = RvBundle(
        bundle_id=manifest["bundle_id"],
        clip_id=manifest["clip_id"],
        spot_timestamp_s=float(manifest["spot_timestamp_s"]),
        points=points,
        bev_memory=bev_memory,
        conditioning=conditioning,
        cameras=tuple(cameras),
        coordinate_frame=manifest.get("coordinate_frame", DEFAULT_COORDINATE_FRAME),
        extra_meta=dict(manifest["extra_meta"]) if "extra_meta" in manifest else {},
    )
    validate_rv_bundle(bundle, max_points=max_points)
    return bundle


def verify_rv_bundle(
    bundle_dir: str | Path,
    *,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> dict[str, Any]:
    """Verify a saved bundle on disk and return a structured pass/fail report."""
    bdir = Path(bundle_dir)
    errors: list[str] = []
    manifest: dict[str, Any] = {}
    try:
        manifest = inspect_rv_bundle_manifest(bdir)
        load_rv_bundle(
            bdir,
            verify_checksums=True,
            max_bundle_bytes=max_bundle_bytes,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    def _report_int(key: str) -> int:
        val = manifest.get(key, 0)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            if key in manifest:
                errors.append(f"BundleSchemaError: manifest.{key} must be a non-negative int, got {val!r}")
            return 0
        return val

    report_total_bytes = _report_int("total_bytes")
    report_uncompressed_bytes = _report_int("uncompressed_bytes")
    return {
        "ok": len(errors) == 0,
        "bundle_dir": str(bdir),
        "bundle_id": manifest.get("bundle_id", "") if isinstance(manifest.get("bundle_id", ""), str) else "",
        "clip_id": manifest.get("clip_id", "") if isinstance(manifest.get("clip_id", ""), str) else "",
        "total_bytes": report_total_bytes,
        "uncompressed_bytes": report_uncompressed_bytes,
        "array_count": len(manifest.get("arrays", {})) if isinstance(manifest.get("arrays"), dict) else 0,
        "errors": errors,
    }


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rv_bundle_saver",
        description="Inspect or verify a Reality View conditioning bundle.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="Print manifest.json summary without loading payload.npz")
    p_ins.add_argument("bundle_dir", type=str)
    p_ver = sub.add_parser("verify", help="Verify checksums, schema, and size caps of a bundle")
    p_ver.add_argument("bundle_dir", type=str)
    p_ver.add_argument("--max-bundle-bytes", type=int, default=DEFAULT_MAX_BUNDLE_BYTES)
    p_ver.add_argument("--max-uncompressed-bytes", type=int, default=DEFAULT_MAX_UNCOMPRESSED_BYTES)

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        try:
            m = inspect_rv_bundle_manifest(args.bundle_dir)
            summary = _inspect_summary(m)
            out = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
        except (BundleError, KeyError, TypeError, ValueError, OSError) as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(out)
        return 0

    rep = verify_rv_bundle(
        args.bundle_dir,
        max_bundle_bytes=args.max_bundle_bytes,
        max_uncompressed_bytes=args.max_uncompressed_bytes,
    )
    print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
    return 0 if rep["ok"] else 1


def _inspect_summary(m: dict[str, Any]) -> dict[str, Any]:
    cameras = m.get("cameras", [])
    if not isinstance(cameras, list):
        raise BundleSchemaError("manifest.cameras must be a list")
    names = []
    for c in cameras:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            raise BundleSchemaError("manifest.cameras entries must be objects with string 'name'")
        names.append(c["name"])
    arrays = m.get("arrays", {})
    return {
        "bundle_id": m.get("bundle_id"),
        "clip_id": m.get("clip_id"),
        "schema_version": m["schema_version"],
        "spot_timestamp_s": m.get("spot_timestamp_s"),
        "total_bytes": m.get("total_bytes"),
        "uncompressed_bytes": m.get("uncompressed_bytes"),
        "compressed": m.get("compressed"),
        "cameras": names,
        "array_count": len(arrays) if isinstance(arrays, dict) else 0,
    }


if __name__ == "__main__":
    raise SystemExit(_cli())
