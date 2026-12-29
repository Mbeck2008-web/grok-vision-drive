"""Reality View runtime diffusion toggle + deterministic offline clip-bundle export/load.

Guarantees:
1. Diffusion toggle (`diffusion_enabled`) defaults to OFF (`False`). When OFF,
   `apply_diffusion_toggle` returns the raw 3D points/splats frame by exact object identity
   with zero copy, zero diffusion imports, and zero callback overhead.
2. Self-contained, byte-deterministic clip bundles containing:
   - `manifest.json` (schema version, clip metadata, `#385` support schema, SHA-256 checksums)
   - `sky.npz` (`SkyModel` grid + source)
   - optional `world_memory.npz` (`WorldMemory` static background voxels)
   - per-frame `frames/f{i:06d}_splats.npz` (raw 3D points/splats: xyz, rgb, footprint_m, labels)
   - per-frame `frames/f{i:06d}_bev_memory.npz` (15 s BEV memory of seen-then-hidden objects)
   - per-frame `frames/f{i:06d}_cond_{cam}.npz` (RGB, metric depth, `#385` SPECTRA-ref support &
     moving masks, `#385` support confidence)
   - `poses.json` (ego pose, chase CameraPose, per-camera `#385` frame_validity diagnostics)
3. Zero safety/actuation/heartbeat imports. Offline/viz only.
"""
from __future__ import annotations

import hashlib
import io
import os
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.lib import format as np_format

from python.data.rv_support_mask import (
    MOVING_VALUE,
    SUPPORT_FILLED_MAX,
    SUPPORT_MEASURED,
    SUPPORT_NO_DEPTH,
    depth_support,
    frame_validity,
)
from python.viz.reality_view_c import CameraPose, camera_from_angles, chase_pose_default
from python.viz.rv_far_view import (
    SkyModel,
    SourceFrame,
    WorldMemory,
    recorded_depth_to_m,
    unproject_unbounded,
)
from python.viz.rv_model_tiers import (
    LIVE_MAX_VRAM_GB,
    TierBudgetError,
    validate_tier_for_mode,
)

BUNDLE_FORMAT = "gvd_rv_clip_bundle"
BUNDLE_SCHEMA_VERSION = 1
BEV_MEMORY_HORIZON_S: float = 15.0
ENV_DIFFUSION_ENABLED = "GVD_RV_DIFFUSION_ENABLED"

_ZIP_FIXED_TIME = (2020, 1, 1, 0, 0, 0)
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})


class RvBundleError(ValueError):
    """Raised on invalid Reality View toggle usage, bundle schema/checksum errors, or bad data."""


# ---------------------------------------------------------------------------
# Runtime diffusion toggle (default OFF, zero overhead when OFF)
# ---------------------------------------------------------------------------


def _parse_env_bool(raw: str, name: str) -> bool:
    s = raw.strip().lower()
    if s in _TRUE_STRINGS:
        return True
    if s in _FALSE_STRINGS:
        return False
    raise ValueError(f"invalid boolean env value for {name}: {raw!r}")


def resolve_diffusion_enabled(
    cfg: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    cli: bool | None = None,
) -> bool:
    """Resolve `diffusion_enabled` with strict typing and precedence: cli > env > cfg > False."""
    if cli is not None:
        if not isinstance(cli, bool):
            raise ValueError(f"cli diffusion_enabled must be bool or None, got {cli!r}")
        return cli
    if env is not None and ENV_DIFFUSION_ENABLED in env:
        raw_env = env[ENV_DIFFUSION_ENABLED]
        if not isinstance(raw_env, str):
            raise ValueError(f"env {ENV_DIFFUSION_ENABLED} must be str, got {raw_env!r}")
        return _parse_env_bool(raw_env, ENV_DIFFUSION_ENABLED)
    if cfg is not None and "diffusion_enabled" in cfg:
        val = cfg["diffusion_enabled"]
        if not isinstance(val, bool):
            raise ValueError(f"cfg['diffusion_enabled'] must be bool, got {val!r}")
        return val
    return False


class DiffusionToggle:
    """Runtime on/off toggle for Reality View diffusion (default OFF)."""

    def __init__(
        self,
        *,
        diffusion_enabled: bool = False,
        tier_name: str = "small",
        mode: str = "live",
        available_vram_gb: float = LIVE_MAX_VRAM_GB,
    ) -> None:
        if not isinstance(diffusion_enabled, bool):
            raise TypeError(f"diffusion_enabled must be bool, got {diffusion_enabled!r}")
        self._enabled = diffusion_enabled
        self.tier_name = str(tier_name)
        self.mode = str(mode)
        self.available_vram_gb = float(available_vram_gb)
        self.passthrough_count = 0
        self.diffused_count = 0
        if self._enabled:
            validate_tier_for_mode(self.tier_name, self.mode, available_vram_gb=self.available_vram_gb)

    @property
    def diffusion_enabled(self) -> bool:
        return self._enabled

    @property
    def render_mode(self) -> str:
        return "diffusion" if self._enabled else "raw_splats"

    def set_enabled(self, enabled: bool) -> bool:
        if not isinstance(enabled, bool):
            raise TypeError(f"enabled must be bool, got {enabled!r}")
        if enabled:
            validate_tier_for_mode(self.tier_name, self.mode, available_vram_gb=self.available_vram_gb)
        self._enabled = enabled
        return self._enabled

    def toggle(self) -> bool:
        return self.set_enabled(not self._enabled)


def apply_diffusion_toggle(
    raw_frame: Any,
    state: DiffusionToggle,
    diffuse_fn: Callable[[Any, Any], Any] | None = None,
    *,
    context: Any = None,
) -> Any:
    """Dispatch raw 3D points/splats render through optional diffusion.

    When `state.diffusion_enabled` is False: returns `raw_frame` directly by identity
    (zero copy, zero callback invocation, zero overhead).
    When True: requires a callable `diffuse_fn` and returns `diffuse_fn(raw_frame, context)`.
    """
    if not state.diffusion_enabled:
        state.passthrough_count += 1
        return raw_frame
    if diffuse_fn is None or not callable(diffuse_fn):
        raise RvBundleError("diffusion_enabled is True but no callable diffuse_fn was provided")
    out = diffuse_fn(raw_frame, context)
    state.diffused_count += 1
    return out


# ---------------------------------------------------------------------------
# 15 s BEV memory of seen-then-hidden objects
# ---------------------------------------------------------------------------


def _check_finite_tuple(vals: Sequence[float], length: int, name: str) -> tuple[float, ...]:
    if len(vals) != length:
        raise RvBundleError(f"{name} must have length {length}, got {len(vals)}")
    out = tuple(float(v) for v in vals)
    if not all(math.isfinite(v) for v in out):
        raise RvBundleError(f"{name} must be finite, got {vals!r}")
    return out


@dataclass(frozen=True)
class BevMemoryEntry:
    """One observed object detection in world/BEV coordinates."""

    track_id: int
    pos_xyz: tuple[float, float, float]
    vel_xy: tuple[float, float]
    size_lwh: tuple[float, float, float]
    yaw_rad: float
    class_id: int = 0
    confidence: float = 1.0


@dataclass(frozen=True)
class BevMemorySnapshot:
    """Fixed-dtype deterministic snapshot of the 15 s BEV object memory at one frame."""

    t_s: float
    horizon_s: float
    track_id: np.ndarray    # (M,) int64
    pos_xyz: np.ndarray     # (M, 3) float32
    vel_xy: np.ndarray      # (M, 2) float32
    size_lwh: np.ndarray    # (M, 3) float32
    yaw_rad: np.ndarray     # (M,) float32
    class_id: np.ndarray    # (M,) int32
    age_s: np.ndarray       # (M,) float32
    visible: np.ndarray     # (M,) bool
    confidence: np.ndarray  # (M,) float32
    # P7 V2 optional fields (present only when the opt-in GVD_P7_BEV_MEMORY flag wrote them).
    cov_xy: np.ndarray | None = None      # (M, 2, 2) float32
    p_exist: np.ndarray | None = None     # (M,) float32
    vis_state: np.ndarray | None = None   # (M,) int8
    mode_probs: np.ndarray | None = None  # (M, 2) float32
    schema_version: int = 1

    def __len__(self) -> int:
        return int(self.track_id.shape[0])


BEV_MEMORY_V2_SCHEMA_VERSION = 2
_BEV_V2_KEYS = ("cov_xy", "p_exist", "vis_state", "mode_probs")
ENV_BEV_MEMORY_V2 = "GVD_P7_BEV_MEMORY"
_FLAG_TRUE = frozenset({"1", "true", "yes", "on"})
_FLAG_FALSE = frozenset({"", "0", "false", "no", "off"})


def _bev_memory_v2_enabled(flag: bool | None) -> bool:
    """Opt-in P7 BEV memory V2 flag. Explicit bool wins; else env GVD_P7_BEV_MEMORY; default off."""
    if flag is not None:
        if not isinstance(flag, bool):
            raise RvBundleError(f"bev_memory_v2 must be bool or None, got {flag!r}")
        return flag
    raw = os.environ.get(ENV_BEV_MEMORY_V2)
    if raw is None:
        return False
    val = raw.strip().lower()
    if val in _FLAG_TRUE:
        return True
    if val in _FLAG_FALSE:
        return False
    raise RvBundleError(f"{ENV_BEV_MEMORY_V2} must be one of 1/0/true/false/yes/no/on/off, got {raw!r}")


def _bev_v2_arrays(bm: "BevMemorySnapshot") -> dict[str, np.ndarray] | None:
    """Validated V2 arrays of a snapshot, or None when it carries no V2 fields."""
    present = [getattr(bm, k, None) is not None for k in _BEV_V2_KEYS]
    if not any(present):
        return None
    if not all(present):
        raise RvBundleError("BEV memory V2 snapshot must carry all of cov_xy, p_exist, vis_state, mode_probs")
    m = int(np.asarray(bm.track_id).shape[0])
    cov = np.asarray(bm.cov_xy, dtype=np.float32)
    pe = np.asarray(bm.p_exist, dtype=np.float32)
    vs = np.asarray(bm.vis_state)
    mp = np.asarray(bm.mode_probs, dtype=np.float32)
    if cov.shape != (m, 2, 2) or pe.shape != (m,) or vs.shape != (m,) or mp.shape != (m, 2):
        raise RvBundleError("BEV memory V2 field shapes do not match track count")
    if vs.dtype.kind not in "iu":
        raise RvBundleError("BEV memory vis_state must be integer")
    if not (np.all(np.isfinite(cov)) and np.all(np.isfinite(pe)) and np.all(np.isfinite(mp))):
        raise RvBundleError("BEV memory V2 fields must be finite")
    if np.any((vs < 0) | (vs > 2)):
        raise RvBundleError("BEV memory vis_state must be 0, 1 or 2")
    return {
        "bev_memory_schema_version": np.array(BEV_MEMORY_V2_SCHEMA_VERSION, dtype=np.int32),
        "cov_xy": cov,
        "p_exist": pe,
        "vis_state": vs.astype(np.int8),
        "mode_probs": mp,
    }


@dataclass
class _TrackedObject:
    track_id: int
    pos_xyz: tuple[float, float, float]
    vel_xy: tuple[float, float]
    size_lwh: tuple[float, float, float]
    yaw_rad: float
    class_id: int
    last_seen_t: float
    base_confidence: float


class BevObjectMemory:
    """Rolling 15 s BEV memory retaining seen-then-hidden dynamic objects with constant-velocity prediction."""

    def __init__(self, horizon_s: float = BEV_MEMORY_HORIZON_S) -> None:
        if isinstance(horizon_s, bool) or not isinstance(horizon_s, (int, float)):
            raise ValueError(f"horizon_s must be a positive finite number, got {horizon_s!r}")
        h = float(horizon_s)
        if not (math.isfinite(h) and h > 0.0):
            raise ValueError(f"horizon_s must be positive and finite, got {horizon_s!r}")
        self.horizon_s = h
        self._tracks: dict[int, _TrackedObject] = {}
        self._last_t_s: float | None = None

    def update(self, t_s: float, detections: Sequence[BevMemoryEntry]) -> BevMemorySnapshot:
        if isinstance(t_s, bool) or not isinstance(t_s, (int, float)) or not math.isfinite(float(t_s)):
            raise RvBundleError(f"t_s must be finite, got {t_s!r}")
        t = float(t_s)
        if self._last_t_s is not None and t < self._last_t_s:
            raise RvBundleError(f"non-monotonic timestamp: t_s={t} < previous {self._last_t_s}")
        # Validate ALL detections into a staging dict before mutating any state (atomic update).
        staged: dict[int, _TrackedObject] = {}
        for det in detections:
            tid = int(det.track_id)
            pos = _check_finite_tuple(det.pos_xyz, 3, "pos_xyz")
            vel = _check_finite_tuple(det.vel_xy, 2, "vel_xy")
            size = _check_finite_tuple(det.size_lwh, 3, "size_lwh")
            if any(s <= 0.0 for s in size):
                raise RvBundleError(f"size_lwh must be positive, got {size!r}")
            yaw = float(det.yaw_rad)
            conf = float(det.confidence)
            if not math.isfinite(yaw):
                raise RvBundleError(f"yaw_rad must be finite, got {det.yaw_rad!r}")
            if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
                raise RvBundleError(f"confidence must be in [0, 1], got {det.confidence!r}")
            staged[tid] = _TrackedObject(
                track_id=tid,
                pos_xyz=(pos[0], pos[1], pos[2]),
                vel_xy=(vel[0], vel[1]),
                size_lwh=(size[0], size[1], size[2]),
                yaw_rad=yaw,
                class_id=int(det.class_id),
                last_seen_t=t,
                base_confidence=conf,
            )

        # Commit: every input validated, now mutate
        self._last_t_s = t
        self._tracks.update(staged)
        seen_now: set[int] = set(staged.keys())

        # Prune tracks strictly older than horizon_s
        expired = [tid for tid, tr in self._tracks.items() if (t - tr.last_seen_t) > self.horizon_s]
        for tid in expired:
            del self._tracks[tid]

        ordered = [self._tracks[tid] for tid in sorted(self._tracks.keys())]
        m = len(ordered)
        if m == 0:
            return BevMemorySnapshot(
                t_s=t,
                horizon_s=self.horizon_s,
                track_id=np.empty(0, dtype=np.int64),
                pos_xyz=np.empty((0, 3), dtype=np.float32),
                vel_xy=np.empty((0, 2), dtype=np.float32),
                size_lwh=np.empty((0, 3), dtype=np.float32),
                yaw_rad=np.empty(0, dtype=np.float32),
                class_id=np.empty(0, dtype=np.int32),
                age_s=np.empty(0, dtype=np.float32),
                visible=np.empty(0, dtype=bool),
                confidence=np.empty(0, dtype=np.float32),
            )

        tids = np.empty(m, dtype=np.int64)
        pos_arr = np.empty((m, 3), dtype=np.float32)
        vel_arr = np.empty((m, 2), dtype=np.float32)
        size_arr = np.empty((m, 3), dtype=np.float32)
        yaw_arr = np.empty(m, dtype=np.float32)
        cls_arr = np.empty(m, dtype=np.int32)
        age_arr = np.empty(m, dtype=np.float32)
        vis_arr = np.empty(m, dtype=bool)
        conf_arr = np.empty(m, dtype=np.float32)

        for idx, tr in enumerate(ordered):
            age = max(0.0, t - tr.last_seen_t)
            is_vis = tr.track_id in seen_now
            px = tr.pos_xyz[0] + (0.0 if is_vis else tr.vel_xy[0] * age)
            py = tr.pos_xyz[1] + (0.0 if is_vis else tr.vel_xy[1] * age)
            pz = tr.pos_xyz[2]
            if is_vis:
                c = tr.base_confidence
            else:
                decay = max(0.05, 1.0 - 0.85 * (age / self.horizon_s))
                c = tr.base_confidence * decay
            tids[idx] = tr.track_id
            pos_arr[idx] = (px, py, pz)
            vel_arr[idx] = tr.vel_xy
            size_arr[idx] = tr.size_lwh
            yaw_arr[idx] = tr.yaw_rad
            cls_arr[idx] = tr.class_id
            age_arr[idx] = age
            vis_arr[idx] = is_vis
            conf_arr[idx] = c

        return BevMemorySnapshot(
            t_s=t,
            horizon_s=self.horizon_s,
            track_id=tids,
            pos_xyz=pos_arr,
            vel_xy=vel_arr,
            size_lwh=size_arr,
            yaw_rad=yaw_arr,
            class_id=cls_arr,
            age_s=age_arr,
            visible=vis_arr,
            confidence=conf_arr,
        )


# ---------------------------------------------------------------------------
# Bundle data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawSplats:
    """Raw 3D points/splats for one frame."""

    xyz: np.ndarray          # (N, 3) float32
    rgb: np.ndarray          # (N, 3) uint8
    footprint_m: np.ndarray  # (N,) float32
    labels: np.ndarray | None = None  # optional (N,) int32

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float32)
        rgb = np.asarray(self.rgb, dtype=np.uint8)
        foot = np.asarray(self.footprint_m, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise RvBundleError(f"splats.xyz must have shape (N, 3), got {xyz.shape}")
        n = xyz.shape[0]
        if rgb.shape != (n, 3):
            raise RvBundleError(f"splats.rgb must have shape ({n}, 3), got {rgb.shape}")
        if foot.shape != (n,):
            raise RvBundleError(f"splats.footprint_m must have shape ({n},), got {foot.shape}")
        if n > 0 and not np.all(np.isfinite(xyz)):
            raise RvBundleError("splats.xyz contains non-finite values")
        if n > 0 and not (np.all(np.isfinite(foot)) and np.all(foot >= 0.0)):
            raise RvBundleError("splats.footprint_m must be finite and >= 0")
        lbl = None
        if self.labels is not None:
            lbl = np.asarray(self.labels, dtype=np.int32)
            if lbl.shape != (n,):
                raise RvBundleError(f"splats.labels must have shape ({n},), got {lbl.shape}")
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "footprint_m", foot)
        object.__setattr__(self, "labels", lbl)


@dataclass(frozen=True)
class EgoPose:
    """Ego vehicle pose at one frame."""

    t_s: float
    pos_m: tuple[float, float, float]
    direction: tuple[float, float, float]
    up: tuple[float, float, float]
    speed_mps: float = 0.0
    yaw_rate: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.t_s)):
            raise RvBundleError(f"ego t_s must be finite, got {self.t_s!r}")
        pos = _check_finite_tuple(self.pos_m, 3, "ego.pos_m")
        direc = _check_finite_tuple(self.direction, 3, "ego.direction")
        up = _check_finite_tuple(self.up, 3, "ego.up")
        if not (math.isfinite(float(self.speed_mps)) and math.isfinite(float(self.yaw_rate))):
            raise RvBundleError("ego speed_mps and yaw_rate must be finite")
        object.__setattr__(self, "t_s", float(self.t_s))
        object.__setattr__(self, "pos_m", pos)
        object.__setattr__(self, "direction", direc)
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "speed_mps", float(self.speed_mps))
        object.__setattr__(self, "yaw_rate", float(self.yaw_rate))

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": self.t_s,
            "pos_m": list(self.pos_m),
            "direction": list(self.direction),
            "up": list(self.up),
            "speed_mps": self.speed_mps,
            "yaw_rate": self.yaw_rate,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EgoPose":
        return cls(
            t_s=float(d["t_s"]),
            pos_m=tuple(float(x) for x in d["pos_m"]),
            direction=tuple(float(x) for x in d["direction"]),
            up=tuple(float(x) for x in d["up"]),
            speed_mps=float(d.get("speed_mps", 0.0)),
            yaw_rate=float(d.get("yaw_rate", 0.0)),
        )


@dataclass(frozen=True)
class ConditioningFrame:
    """Per-camera depth/support/moving/RGB conditioning aligned with #385 `rv_support_mask`."""

    cam_id: str
    rgb: np.ndarray                 # (H, W, 3) uint8
    depth_m: np.ndarray             # (H, W) float32
    support: np.ndarray             # (H, W) uint8 (SPECTRA-ref: 0=measured, 1..254=filled, 255=no_depth)
    moving: np.ndarray              # (H, W) uint8 (255=moving, 0=static)
    support_confidence: np.ndarray  # (H, W) float32 [0, 1] from rv_support_mask.depth_support
    validity: dict[str, Any]        # rv_support_mask.frame_validity().to_dict()

    @classmethod
    def from_arrays(
        cls,
        *,
        cam_id: str,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        support: np.ndarray | None = None,
        moving: np.ndarray | None = None,
        sem: np.ndarray | None = None,
        dynamic_ids: Sequence[int] = (),
        boxes: Sequence[Sequence[float]] = (),
    ) -> "ConditioningFrame":
        rgb_a = np.asarray(rgb, dtype=np.uint8)
        d_a = np.asarray(depth_m, dtype=np.float32)
        if rgb_a.ndim != 3 or rgb_a.shape[2] != 3:
            raise RvBundleError(f"cond.rgb must have shape (H, W, 3), got {rgb_a.shape}")
        if d_a.ndim != 2 or d_a.shape != rgb_a.shape[:2]:
            raise RvBundleError(f"cond.depth_m shape {d_a.shape} != rgb HxW {rgb_a.shape[:2]}")
        h, w = d_a.shape

        if support is None:
            valid_d = np.isfinite(d_a) & (d_a > 0.0)
            sup_a = np.where(valid_d, SUPPORT_MEASURED, SUPPORT_NO_DEPTH).astype(np.uint8)
        else:
            sup_a = np.asarray(support, dtype=np.uint8)
            if sup_a.shape != (h, w):
                raise RvBundleError(f"cond.support shape {sup_a.shape} != depth shape {(h, w)}")

        if moving is None:
            mov_a = np.zeros((h, w), dtype=np.uint8)
        else:
            mov_a = np.asarray(moving)
            if mov_a.shape != (h, w):
                raise RvBundleError(f"cond.moving shape {mov_a.shape} != depth shape {(h, w)}")
            if mov_a.dtype == bool:
                mov_a = np.where(mov_a, MOVING_VALUE, 0).astype(np.uint8)
            else:
                mov_a = mov_a.astype(np.uint8)

        try:
            sm = depth_support(d_a, support=sup_a)
            fv = frame_validity(
                d_a,
                support=sup_a,
                moving=mov_a,
                sem=sem,
                dynamic_ids=dynamic_ids,
                boxes=boxes,
            ).to_dict()
        except ValueError as exc:
            raise RvBundleError(str(exc)) from exc

        return cls(
            cam_id=str(cam_id),
            rgb=rgb_a,
            depth_m=d_a,
            support=sup_a,
            moving=mov_a,
            support_confidence=sm.confidence.astype(np.float32),
            validity=fv,
        )


@dataclass(frozen=True)
class BundleFrame:
    """One complete Reality View frame stored in a clip bundle."""

    frame_index: int
    ego_pose: EgoPose
    chase_cam: CameraPose
    splats: RawSplats
    conditioning: Mapping[str, ConditioningFrame]
    bev_memory: BevMemorySnapshot


@dataclass(frozen=True)
class LoadedClipBundle:
    """Deserialized, verified Reality View clip bundle."""

    bundle_dir: Path
    manifest: dict[str, Any]
    sky: SkyModel
    frames: tuple[BundleFrame, ...]
    world_memory_xyz: np.ndarray | None = None
    world_memory_rgb: np.ndarray | None = None
    world_memory_foot: np.ndarray | None = None
    world_memory_t: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Deterministic serialization helpers
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _write_deterministic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write a byte-deterministic uncompressed .npz archive with fixed ZIP timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.ascontiguousarray(arrays[key])
            buf = io.BytesIO()
            np_format.write_array(buf, arr, version=(1, 0), allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_ZIP_FIXED_TIME)
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, buf.getvalue())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _camera_pose_to_dict(cam: CameraPose) -> dict[str, Any]:
    return {
        "cam_id": str(cam.cam_id),
        "pos": [float(x) for x in cam.pos],
        "right": [float(x) for x in cam.right],
        "up": [float(x) for x in cam.up],
        "fwd": [float(x) for x in cam.fwd],
        "width": int(cam.width),
        "height": int(cam.height),
        "fx": float(cam.fx),
        "fy": float(cam.fy),
        "cx": float(cam.cx),
        "cy": float(cam.cy),
        "near_m": float(cam.near_m),
        "far_m": float(cam.far_m),
    }


def _camera_pose_from_dict(d: Mapping[str, Any]) -> CameraPose:
    return CameraPose(
        cam_id=str(d["cam_id"]),
        pos=(float(d["pos"][0]), float(d["pos"][1]), float(d["pos"][2])),
        right=(float(d["right"][0]), float(d["right"][1]), float(d["right"][2])),
        up=(float(d["up"][0]), float(d["up"][1]), float(d["up"][2])),
        fwd=(float(d["fwd"][0]), float(d["fwd"][1]), float(d["fwd"][2])),
        width=int(d["width"]),
        height=int(d["height"]),
        fx=float(d["fx"]),
        fy=float(d["fy"]),
        cx=float(d["cx"]),
        cy=float(d["cy"]),
        near_m=float(d["near_m"]),
        far_m=float(d["far_m"]),
    )


_CAM_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def _validate_cam_id(cam_id: Any) -> str:
    """Camera ids become file-name components: only [A-Za-z0-9_-]+ is allowed."""
    if not isinstance(cam_id, str) or _CAM_ID_RE.fullmatch(cam_id) is None:
        raise RvBundleError(f"invalid cam_id (must match [A-Za-z0-9_-]+): {cam_id!r}")
    return cam_id


def _safe_bundle_path(bundle_root: Path, rel_posix: str) -> Path:
    if not isinstance(rel_posix, str) or not rel_posix or rel_posix.startswith("/"):
        raise RvBundleError(f"invalid manifest relative path: {rel_posix!r}")
    # Cross-platform: reject backslashes, Windows drive prefixes / UNC, and non-canonical
    # segments on both POSIX and Windows path semantics.
    if "\\" in rel_posix or ":" in rel_posix:
        raise RvBundleError(f"invalid manifest relative path (backslash/drive prefix): {rel_posix!r}")
    if PureWindowsPath(rel_posix).drive or PureWindowsPath(rel_posix).is_absolute():
        raise RvBundleError(f"invalid manifest relative path (drive/absolute): {rel_posix!r}")
    raw_parts = rel_posix.split("/")
    if any(seg in ("", ".") for seg in raw_parts):
        raise RvBundleError(f"non-canonical manifest relative path: {rel_posix!r}")
    parts = Path(rel_posix).parts
    if ".." in parts:
        raise RvBundleError(f"path traversal forbidden in manifest: {rel_posix!r}")
    resolved = (bundle_root / rel_posix).resolve()
    root_resolved = bundle_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RvBundleError(f"manifest path escapes bundle root: {rel_posix!r}") from exc
    return resolved


# ---------------------------------------------------------------------------
# Export & Load
# ---------------------------------------------------------------------------


def export_clip_bundle(
    out_dir: str | Path,
    *,
    clip_id: str,
    frames: Sequence[BundleFrame],
    sky: SkyModel,
    world_memory: WorldMemory | None = None,
    diffusion_enabled: bool = False,
    target_tier: str = "large",
    bev_memory_horizon_s: float = BEV_MEMORY_HORIZON_S,
) -> dict[str, Any]:
    """Export a self-contained, byte-deterministic Reality View clip bundle."""
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise RvBundleError("clip_id must be a non-empty string")
    if not frames:
        raise RvBundleError("frames must be non-empty")
    if not isinstance(diffusion_enabled, bool):
        raise RvBundleError("diffusion_enabled must be bool")
    validate_tier_for_mode(target_tier, "offline")
    if isinstance(bev_memory_horizon_s, bool) or not isinstance(bev_memory_horizon_s, (int, float)):
        raise RvBundleError(f"bev_memory_horizon_s must be a positive finite number, got {bev_memory_horizon_s!r}")
    if not (math.isfinite(float(bev_memory_horizon_s)) and float(bev_memory_horizon_s) > 0.0):
        raise RvBundleError(f"bev_memory_horizon_s must be positive and finite, got {bev_memory_horizon_s!r}")
    for fr in frames:
        for cam_id in fr.conditioning.keys():
            _validate_cam_id(cam_id)

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []

    # 1. Sky model
    sky_grid = np.asarray(sky.grid, dtype=np.float32)
    if sky_grid.ndim != 3 or sky_grid.shape[2] != 3 or not np.all(np.isfinite(sky_grid)):
        raise RvBundleError(f"invalid sky grid shape/values: {sky_grid.shape}")
    sky_rel = "sky.npz"
    _write_deterministic_npz(
        root / sky_rel,
        {"grid": sky_grid, "source": np.array(str(sky.source).encode("utf-8"), dtype=np.bytes_)},
    )
    written.append(sky_rel)

    # 2. Optional static WorldMemory
    has_world_memory = False
    if world_memory is not None and len(world_memory) > 0:
        wpos, wrgb, wfoot, wt = world_memory.points()
        wm_rel = "world_memory.npz"
        _write_deterministic_npz(
            root / wm_rel,
            {
                "pos_xyz": np.asarray(wpos, dtype=np.float32),
                "rgb": np.asarray(wrgb, dtype=np.uint8),
                "footprint_m": np.asarray(wfoot, dtype=np.float32),
                "t_s": np.asarray(wt, dtype=np.float64),
            },
        )
        written.append(wm_rel)
        has_world_memory = True

    # 3. Per-frame splats, 15s BEV memory, conditioning frames, and pose/validity table
    all_cams: set[str] = set()
    pose_rows: list[dict[str, Any]] = []
    bev_v2_written = False
    for pos_idx, fr in enumerate(frames):
        tag = f"f{pos_idx:06d}"

        # Raw 3D splats
        splat_arrays: dict[str, np.ndarray] = {
            "xyz": fr.splats.xyz,
            "rgb": fr.splats.rgb,
            "footprint_m": fr.splats.footprint_m,
            "has_labels": np.array(fr.splats.labels is not None, dtype=bool),
        }
        if fr.splats.labels is not None:
            splat_arrays["labels"] = fr.splats.labels
        splat_rel = f"frames/{tag}_splats.npz"
        _write_deterministic_npz(root / splat_rel, splat_arrays)
        written.append(splat_rel)

        # 15 s BEV memory snapshot
        bm = fr.bev_memory
        bev_rel = f"frames/{tag}_bev_memory.npz"
        bev_arrays: dict[str, np.ndarray] = {
                "t_s": np.array(float(bm.t_s), dtype=np.float64),
                "horizon_s": np.array(float(bm.horizon_s), dtype=np.float64),
                "track_id": np.asarray(bm.track_id, dtype=np.int64),
                "pos_xyz": np.asarray(bm.pos_xyz, dtype=np.float32),
                "vel_xy": np.asarray(bm.vel_xy, dtype=np.float32),
                "size_lwh": np.asarray(bm.size_lwh, dtype=np.float32),
                "yaw_rad": np.asarray(bm.yaw_rad, dtype=np.float32),
                "class_id": np.asarray(bm.class_id, dtype=np.int32),
                "age_s": np.asarray(bm.age_s, dtype=np.float32),
                "visible": np.asarray(bm.visible, dtype=bool),
                "confidence": np.asarray(bm.confidence, dtype=np.float32),
        }
        v2 = _bev_v2_arrays(bm)
        if v2 is not None:
            bev_arrays.update(v2)
            bev_v2_written = True
        _write_deterministic_npz(root / bev_rel, bev_arrays)
        written.append(bev_rel)

        # Per-camera conditioning aligned with #385
        cam_meta: dict[str, Any] = {}
        for cam_id in sorted(fr.conditioning.keys()):
            cf = fr.conditioning[cam_id]
            all_cams.add(cam_id)
            cond_rel = f"frames/{tag}_cond_{_validate_cam_id(cam_id)}.npz"
            cond_path = _safe_bundle_path(root, cond_rel)
            _write_deterministic_npz(
                cond_path,
                {
                    "rgb": cf.rgb,
                    "depth_m": cf.depth_m,
                    "support": cf.support,
                    "moving": cf.moving,
                    "support_confidence": cf.support_confidence,
                },
            )
            written.append(cond_rel)
            cam_meta[cam_id] = {"file": cond_rel, "validity": cf.validity}

        pose_rows.append(
            {
                "bundle_idx": pos_idx,
                "frame_index": int(fr.frame_index),
                "ego_pose": fr.ego_pose.to_dict(),
                "chase_cam": _camera_pose_to_dict(fr.chase_cam),
                "splats_file": splat_rel,
                "bev_memory_file": bev_rel,
                "conditioning": cam_meta,
            }
        )

    poses_rel = "poses.json"
    (root / poses_rel).write_bytes(_canonical_json_bytes({"frames": pose_rows}))
    written.append(poses_rel)

    files_sha256 = {rel: _sha256_file(root / rel) for rel in sorted(written)}
    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "clip_id": str(clip_id),
        "frame_count": len(frames),
        "cameras": sorted(all_cams),
        "diffusion_enabled": bool(diffusion_enabled),
        "target_tier": str(target_tier),
        "bev_memory_horizon_s": float(bev_memory_horizon_s),
        "has_world_memory": bool(has_world_memory),
    }
    if bev_v2_written:
        manifest["bev_memory_v2_schema_version"] = BEV_MEMORY_V2_SCHEMA_VERSION
    manifest.update({
        "support_ref_schema": {
            "measured": SUPPORT_MEASURED,
            "filled_max": SUPPORT_FILLED_MAX,
            "no_depth": SUPPORT_NO_DEPTH,
            "moving": MOVING_VALUE,
        },
        "files": files_sha256,
    })
    (root / "manifest.json").write_bytes(_canonical_json_bytes(manifest))
    return manifest


_EXPECTED_SUPPORT_REF_SCHEMA: dict[str, int] = {
    "measured": int(SUPPORT_MEASURED),
    "filled_max": int(SUPPORT_FILLED_MAX),
    "no_depth": int(SUPPORT_NO_DEPTH),
    "moving": int(MOVING_VALUE),
}


def _validate_support_ref_schema(schema: Any) -> None:
    """manifest.support_ref_schema must match the #385 rv_support_mask constants exactly."""
    if not isinstance(schema, dict):
        raise RvBundleError(f"manifest missing/invalid support_ref_schema: {schema!r}")
    for key, expected in _EXPECTED_SUPPORT_REF_SCHEMA.items():
        if key not in schema:
            raise RvBundleError(f"support_ref_schema missing key {key!r}")
        val = schema[key]
        if isinstance(val, bool) or not isinstance(val, int) or val != expected:
            raise RvBundleError(
                f"support_ref_schema[{key!r}]={val!r} does not match #385 constant {expected}"
            )


def _load_artifact(
    root: Path,
    rel: Any,
    files_map: Mapping[str, Any],
    verify_checksums: bool,
) -> Path:
    """Resolve an artifact the loader reads; it must exist and (when verifying) be checksummed."""
    if not isinstance(rel, str):
        raise RvBundleError(f"invalid artifact reference in poses.json: {rel!r}")
    fp = _safe_bundle_path(root, rel)
    if verify_checksums and rel not in files_map:
        raise RvBundleError(f"referenced artifact {rel!r} is not listed in manifest['files'] (checksum bypass)")
    if not fp.is_file():
        raise RvBundleError(f"missing bundle artifact: {rel}")
    return fp


def load_clip_bundle(
    bundle_dir: str | Path,
    *,
    verify_checksums: bool = True,
) -> LoadedClipBundle:
    """Load and verify a self-contained Reality View clip bundle."""
    root = Path(bundle_dir)
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise RvBundleError(f"missing manifest.json in {root}")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RvBundleError(f"invalid manifest.json: {exc}") from exc

    if manifest.get("format") != BUNDLE_FORMAT:
        raise RvBundleError(f"unexpected bundle format: {manifest.get('format')!r}")
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise RvBundleError(f"unsupported schema_version: {manifest.get('schema_version')!r}")
    files_map = manifest.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raise RvBundleError("manifest missing non-empty 'files' checksum table")
    _validate_support_ref_schema(manifest.get("support_ref_schema"))

    for rel, expected_sha in files_map.items():
        fp = _safe_bundle_path(root, rel)
        if not fp.is_file():
            raise RvBundleError(f"missing bundle artifact: {rel}")
        if verify_checksums:
            actual = _sha256_file(fp)
            if actual != expected_sha:
                raise RvBundleError(
                    f"checksum mismatch for {rel}: expected {expected_sha}, got {actual}"
                )

    # Sky model
    sky_path = _load_artifact(root, "sky.npz", files_map, verify_checksums)
    with np.load(sky_path, allow_pickle=False) as zsky:
        sky_grid = np.array(zsky["grid"], dtype=np.float32)
        sky_src = bytes(zsky["source"].item()).decode("utf-8")
    sky = SkyModel(sky_grid, sky_src)

    # Optional static WorldMemory
    w_xyz = w_rgb = w_foot = w_t = None
    if manifest.get("has_world_memory"):
        wm_path = _load_artifact(root, "world_memory.npz", files_map, verify_checksums)
        with np.load(wm_path, allow_pickle=False) as zwm:
            w_xyz = np.array(zwm["pos_xyz"], dtype=np.float32)
            w_rgb = np.array(zwm["rgb"], dtype=np.uint8)
            w_foot = np.array(zwm["footprint_m"], dtype=np.float32)
            w_t = np.array(zwm["t_s"], dtype=np.float64)

    try:
        poses_data = json.loads(
            _load_artifact(root, "poses.json", files_map, verify_checksums).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        if isinstance(exc, RvBundleError):
            raise
        raise RvBundleError(f"invalid poses.json: {exc}") from exc
    if not isinstance(poses_data, dict):
        raise RvBundleError("poses.json must be a JSON object")
    pose_rows = poses_data.get("frames", [])
    if not isinstance(pose_rows, list):
        raise RvBundleError("poses.json 'frames' must be a list")
    if len(pose_rows) != int(manifest.get("frame_count", -1)):
        raise RvBundleError("poses.json frame count does not match manifest.frame_count")

    loaded_frames: list[BundleFrame] = []
    for row in pose_rows:
        ego = EgoPose.from_dict(row["ego_pose"])
        chase = _camera_pose_from_dict(row["chase_cam"])

        with np.load(_load_artifact(root, row["splats_file"], files_map, verify_checksums), allow_pickle=False) as zs:
            has_lbl = bool(zs["has_labels"].item())
            splats = RawSplats(
                xyz=np.array(zs["xyz"], dtype=np.float32),
                rgb=np.array(zs["rgb"], dtype=np.uint8),
                footprint_m=np.array(zs["footprint_m"], dtype=np.float32),
                labels=np.array(zs["labels"], dtype=np.int32) if has_lbl else None,
            )

        with np.load(_load_artifact(root, row["bev_memory_file"], files_map, verify_checksums), allow_pickle=False) as zb:
            v2_kw = _read_bev_v2(zb, row["bev_memory_file"])
            bev = BevMemorySnapshot(
                t_s=float(zb["t_s"].item()),
                horizon_s=float(zb["horizon_s"].item()),
                track_id=np.array(zb["track_id"], dtype=np.int64),
                pos_xyz=np.array(zb["pos_xyz"], dtype=np.float32),
                vel_xy=np.array(zb["vel_xy"], dtype=np.float32),
                size_lwh=np.array(zb["size_lwh"], dtype=np.float32),
                yaw_rad=np.array(zb["yaw_rad"], dtype=np.float32),
                class_id=np.array(zb["class_id"], dtype=np.int32),
                age_s=np.array(zb["age_s"], dtype=np.float32),
                visible=np.array(zb["visible"], dtype=bool),
                confidence=np.array(zb["confidence"], dtype=np.float32),
                **v2_kw,
            )

        cond_map: dict[str, ConditioningFrame] = {}
        for cam_id, cmeta in row["conditioning"].items():
            with np.load(_load_artifact(root, cmeta["file"], files_map, verify_checksums), allow_pickle=False) as zc:
                cond_map[cam_id] = ConditioningFrame(
                    cam_id=str(cam_id),
                    rgb=np.array(zc["rgb"], dtype=np.uint8),
                    depth_m=np.array(zc["depth_m"], dtype=np.float32),
                    support=np.array(zc["support"], dtype=np.uint8),
                    moving=np.array(zc["moving"], dtype=np.uint8),
                    support_confidence=np.array(zc["support_confidence"], dtype=np.float32),
                    validity=dict(cmeta["validity"]),
                )

        loaded_frames.append(
            BundleFrame(
                frame_index=int(row["frame_index"]),
                ego_pose=ego,
                chase_cam=chase,
                splats=splats,
                conditioning=cond_map,
                bev_memory=bev,
            )
        )

    return LoadedClipBundle(
        bundle_dir=root,
        manifest=manifest,
        sky=sky,
        frames=tuple(loaded_frames),
        world_memory_xyz=w_xyz,
        world_memory_rgb=w_rgb,
        world_memory_foot=w_foot,
        world_memory_t=w_t,
    )


# ---------------------------------------------------------------------------
# Real BeamNG clip exporter (e.g. /workspace/rv-preview/v2src/clip015)
# ---------------------------------------------------------------------------


def _read_bev_v2(zb: Any, rel: str) -> dict[str, Any]:
    keys = set(zb.files)
    have = [k for k in _BEV_V2_KEYS if k in keys]
    if not have and "bev_memory_schema_version" not in keys:
        return {}
    if len(have) != len(_BEV_V2_KEYS) or "bev_memory_schema_version" not in keys:
        raise RvBundleError(f"{rel}: incomplete BEV memory V2 field set")
    ver = zb["bev_memory_schema_version"]
    if ver.dtype.kind not in "iu" or int(ver.item()) != BEV_MEMORY_V2_SCHEMA_VERSION:
        raise RvBundleError(f"{rel}: unsupported bev_memory_schema_version")
    vs = np.array(zb["vis_state"])
    if vs.dtype != np.int8:
        raise RvBundleError(f"{rel}: vis_state must be int8")
    out = {
        "cov_xy": np.array(zb["cov_xy"], dtype=np.float32),
        "p_exist": np.array(zb["p_exist"], dtype=np.float32),
        "vis_state": vs,
        "mode_probs": np.array(zb["mode_probs"], dtype=np.float32),
        "schema_version": BEV_MEMORY_V2_SCHEMA_VERSION,
    }
    m = int(np.asarray(zb["track_id"]).shape[0])
    if (out["cov_xy"].shape != (m, 2, 2) or out["p_exist"].shape != (m,) or vs.shape != (m,)
            or out["mode_probs"].shape != (m, 2)):
        raise RvBundleError(f"{rel}: BEV memory V2 field shapes do not match track count")
    for k in ("cov_xy", "p_exist", "mode_probs"):
        if np.asarray(zb[k]).dtype != np.float32 or not np.all(np.isfinite(out[k])):
            raise RvBundleError(f"{rel}: {k} must be finite float32")
    if np.any((vs < 0) | (vs > 2)):
        raise RvBundleError(f"{rel}: vis_state must be 0, 1 or 2")
    return out


def load_clip_bundle_bev_memory_v2(bundle_dir: str | Path, *, verify_checksums: bool = True):
    """Return per-frame BevMemorySnapshotV2 list, or None when the bundle has no V2 fields (old bundle)."""
    from python.perception.bev_memory import BevMemorySnapshotV2

    loaded = load_clip_bundle(bundle_dir, verify_checksums=verify_checksums)
    if not any(fr.bev_memory.schema_version == BEV_MEMORY_V2_SCHEMA_VERSION for fr in loaded.frames):
        return None
    out = []
    for fr in loaded.frames:
        bm = fr.bev_memory
        if bm.schema_version != BEV_MEMORY_V2_SCHEMA_VERSION:
            raise RvBundleError("bundle mixes V1 and V2 BEV memory frames")
        out.append(BevMemorySnapshotV2(
            t_s=float(bm.t_s), horizon_s=float(bm.horizon_s), track_id=bm.track_id, pos_xyz=bm.pos_xyz,
            vel_xy=bm.vel_xy, size_lwh=bm.size_lwh, yaw_rad=bm.yaw_rad, class_id=bm.class_id,
            age_s=bm.age_s, visible=bm.visible, confidence=bm.confidence, cov_xy=bm.cov_xy,
            p_exist=bm.p_exist, vis_state=bm.vis_state, mode_probs=bm.mode_probs,
        ))
    return out


def _read_rgb_png(path: Path) -> np.ndarray:
    try:
        import cv2
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RvBundleError(f"failed to read RGB image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _read_uint16_png(path: Path) -> np.ndarray:
    try:
        import cv2
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RvBundleError(f"failed to read depth image: {path}")
        return np.asarray(arr, dtype=np.uint16)
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path), dtype=np.uint16)


def _cam_pose_from_meta(cam_id: str, meta: Mapping[str, Any]) -> CameraPose:
    w, h = int(meta["resolution"][0]), int(meta["resolution"][1])
    k = meta.get("K")
    if isinstance(k, list) and len(k) == 4:
        fx, fy, cx, cy = (float(x) for x in k)
    else:
        fx = float(meta["intrinsics"]["fx"])
        fy = float(meta["intrinsics"]["fy"])
        cx = float(meta["intrinsics"]["cx"])
        cy = float(meta["intrinsics"]["cy"])
    cam = camera_from_angles(
        cam_id=cam_id,
        pos_m=tuple(float(x) for x in meta["pos_m"]),
        yaw_deg=float(meta.get("yaw_deg", 0.0)),
        pitch_deg=float(meta.get("pitch_deg", 0.0)),
        fov_v_deg=float(meta["fov_v"]),
        width=w,
        height=h,
        near_m=float(meta.get("near_m", 0.05)),
        far_m=float(meta.get("far_m", 300.0)),
    )
    return CameraPose(
        cam_id=cam.cam_id,
        pos=cam.pos,
        right=cam.right,
        up=cam.up,
        fwd=cam.fwd,
        width=cam.width,
        height=cam.height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        near_m=cam.near_m,
        far_m=cam.far_m,
    )


def _detections_from_traffic(traffic: Any) -> list[BevMemoryEntry]:
    if not isinstance(traffic, list):
        return []
    out: list[BevMemoryEntry] = []
    for item in traffic:
        if not isinstance(item, Mapping):
            continue
        pos = item.get("pos")
        vel = item.get("vel", [0.0, 0.0, 0.0])
        if not (isinstance(pos, list) and len(pos) >= 3):
            continue
        tid = int(item.get("id", 0))
        out.append(
            BevMemoryEntry(
                track_id=tid,
                pos_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
                vel_xy=(float(vel[0]), float(vel[1])) if isinstance(vel, list) and len(vel) >= 2 else (0.0, 0.0),
                size_lwh=(
                    max(0.5, float(item.get("length_m", 4.5))),
                    max(0.5, float(item.get("width_m", 2.0))),
                    max(0.5, float(item.get("height_m", 1.5))),
                ),
                yaw_rad=float(item.get("heading_rad", 0.0)),
                class_id=5,  # CAR in sem_classes.json
                confidence=1.0,
            )
        )
    return out


def export_beamng_clip_bundle(
    clip_dir: str | Path,
    out_dir: str | Path,
    *,
    depth_dir: str | Path | None = None,
    cam_id: str = "main",
    start_frame: int = 0,
    max_frames: int = 16,
    stride: int = 4,
    target_tier: str = "large",
    bev_memory_horizon_s: float = BEV_MEMORY_HORIZON_S,
    bev_memory_v2: bool | None = None,
) -> dict[str, Any]:
    """Export a deterministic Reality View clip bundle directly from a recorded BeamNG clip directory."""
    cdir = Path(clip_dir)
    state_path = cdir / "state.jsonl"
    if not state_path.is_file():
        raise RvBundleError(f"missing state.jsonl in {cdir}")
    rows = [json.loads(line) for line in state_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = rows[int(start_frame) : int(start_frame) + int(max_frames)]
    if not selected:
        raise RvBundleError("no frames selected from state.jsonl")

    ddir = Path(depth_dir) if depth_dir is not None else None
    use_v2 = _bev_memory_v2_enabled(bev_memory_v2)
    mem = BevObjectMemory(horizon_s=bev_memory_horizon_s)
    if use_v2:
        from python.perception.bev_mem_wire import row_to_bev_inputs
        from python.perception.bev_memory import GvdBevMem

        mem_v2 = GvdBevMem(horizon_s=bev_memory_horizon_s)
    chase = chase_pose_default(width=320, height=180)
    sky_dirs_all: list[np.ndarray] = []
    sky_rgb_all: list[np.ndarray] = []
    bundle_frames: list[BundleFrame] = []

    for row in selected:
        idx = int(row["i"])
        t_s = float(row["t"])
        ego_raw = row["ego"]
        ego = EgoPose(
            t_s=t_s,
            pos_m=tuple(float(x) for x in ego_raw["pos"]),
            direction=tuple(float(x) for x in ego_raw["dir"]),
            up=tuple(float(x) for x in ego_raw["up"]),
            speed_mps=float(ego_raw.get("speed_mps", 0.0)),
            yaw_rate=float(ego_raw.get("yaw_rate", 0.0)),
        )
        cam_meta = row["cams"][cam_id]
        cam_pose = _cam_pose_from_meta(cam_id, cam_meta)
        rgb = _read_rgb_png(cdir / cam_meta["file"])
        h, w = rgb.shape[:2]

        # Locate uint16 cm depth PNG (either under clip_dir or separate depth_dir such as gt_eval_only)
        depth_path: Path | None = None
        depth_key = f"{cam_id}_depth"
        if depth_key in row["cams"]:
            cand = cdir / row["cams"][depth_key]["file"]
            if cand.is_file():
                depth_path = cand
        if depth_path is None and ddir is not None:
            cand = ddir / depth_key / f"{idx // 1000:03d}" / f"{idx:06d}.png"
            if cand.is_file():
                depth_path = cand

        if depth_path is not None:
            depth_cm = _read_uint16_png(depth_path)
            depth_m = recorded_depth_to_m(depth_cm, float(cam_meta.get("far_m", 300.0))).astype(np.float32)
        else:
            depth_m = np.full((h, w), np.nan, dtype=np.float32)

        sf = SourceFrame(cam=cam_pose, rgb=rgb, depth_m=depth_m, stride=max(1, int(stride)))
        pts, cols, foot = unproject_unbounded(sf)
        splats = RawSplats(
            xyz=pts.astype(np.float32),
            rgb=cols.astype(np.uint8),
            footprint_m=foot.astype(np.float32),
        )

        # Sample sky pixels from no-return upper half
        no_ret = ~np.isfinite(depth_m) | (depth_m <= 0.0)
        if np.any(no_ret[: h // 2, :]):
            yy, xx = np.nonzero(no_ret[: h // 2 : max(1, int(stride)), :: max(1, int(stride))])
            if yy.size > 0:
                py = yy * max(1, int(stride))
                px = xx * max(1, int(stride))
                u_norm = (px.astype(np.float64) - cam_pose.cx) / cam_pose.fx
                v_norm = (cam_pose.cy - py.astype(np.float64)) / cam_pose.fy
                fwd = np.asarray(cam_pose.fwd, np.float64)
                up_v = np.asarray(cam_pose.up, np.float64)
                right = np.asarray(cam_pose.right, np.float64)
                dirs = fwd[None, :] + u_norm[:, None] * right[None, :] + v_norm[:, None] * up_v[None, :]
                sky_dirs_all.append(dirs)
                sky_rgb_all.append(rgb[py, px])

        cond = ConditioningFrame.from_arrays(cam_id=cam_id, rgb=rgb, depth_m=depth_m)
        if use_v2:
            # P7 V2 memory: sim clock (ego.sim_t), world-frame traffic, V1 fields kept for old readers.
            try:
                t_sim, ego_xy, dets_v2 = row_to_bev_inputs(row)
                s2 = mem_v2.update(t_sim, ego_xy, dets_v2)
            except ValueError as exc:
                raise RvBundleError(f"BEV memory V2 rejected frame {idx}: {exc}") from exc
            bev_snap = BevMemorySnapshot(
                t_s=float(s2.t_s),
                horizon_s=float(s2.horizon_s),
                track_id=s2.track_id,
                pos_xyz=s2.pos_xyz,
                vel_xy=s2.vel_xy,
                size_lwh=s2.size_lwh,
                yaw_rad=s2.yaw_rad,
                class_id=s2.class_id,
                age_s=s2.age_s,
                visible=s2.visible,
                confidence=s2.confidence,
                cov_xy=s2.cov_xy,
                p_exist=s2.p_exist,
                vis_state=s2.vis_state,
                mode_probs=s2.mode_probs,
                schema_version=BEV_MEMORY_V2_SCHEMA_VERSION,
            )
        else:
            bev_snap = mem.update(t_s=t_s, detections=_detections_from_traffic(row.get("traffic")))
        bundle_frames.append(
            BundleFrame(
                frame_index=idx,
                ego_pose=ego,
                chase_cam=chase,
                splats=splats,
                conditioning={cam_id: cond},
                bev_memory=bev_snap,
            )
        )

    if sky_dirs_all:
        sky = SkyModel.from_samples(np.concatenate(sky_dirs_all, axis=0), np.concatenate(sky_rgb_all, axis=0))
    else:
        sky = SkyModel.from_samples(np.empty((0, 3)), np.empty((0, 3)))

    return export_clip_bundle(
        out_dir,
        clip_id=cdir.name,
        frames=bundle_frames,
        sky=sky,
        diffusion_enabled=False,
        target_tier=target_tier,
        bev_memory_horizon_s=bev_memory_horizon_s,
    )
