"""Fixed per-camera canonical pose warp across all 8 GVD cameras.

Computes static per-camera rotational homographies from BeamNG camera rig
extrinsics/intrinsics to canonical virtual poses (level horizon ``pitch=0``,
``roll=0``, consistent FOV and yaw per camera slot) and bakes them into
deterministic fixed-point OpenCV remap LUTs (``CV_16SC2`` + ``INTER_LINEAR``).

Because both the live strip (``strip_writer.compose_strip``) and the training
frame cache (``frame_cache.build_frame_cache``) share ``strip_writer.place_sector``
and the same deterministic LUTs, live and cached 2272x192 strips stay
byte-identical when ``canonical_warp=True``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class CamPose:
    """Pinhole camera orientation (GVD vehicle frame) and vertical FOV."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float = 0.0
    fov_v_deg: float = 60.0

    def __post_init__(self) -> None:
        for name in ("yaw_deg", "pitch_deg", "roll_deg", "fov_v_deg"):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if not (0.0 < float(self.fov_v_deg) < 180.0):
            raise ValueError(f"fov_v_deg must be in (0, 180), got {self.fov_v_deg!r}")


# Canonical virtual poses for all 8 GVD cameras:
# level horizon (pitch=0, roll=0) with fixed nominal yaw and vertical FOV per slot.
CANONICAL_POSES: dict[str, CamPose] = {
    "repeatL": CamPose(yaw_deg=-150.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=55.4),
    "pillarL": CamPose(yaw_deg=-78.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=65.3),
    "wide": CamPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=88.7),
    "main": CamPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=34.0),
    "narrow": CamPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=21.4),
    "pillarR": CamPose(yaw_deg=78.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=65.3),
    "repeatR": CamPose(yaw_deg=150.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=55.4),
    "rear": CamPose(yaw_deg=180.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=80.0),
}


@dataclass(frozen=True)
class WarpLUT:
    """Deterministic fixed-point OpenCV remap lookup table."""

    map1: np.ndarray  # int16, shape (dst_h, dst_w, 2)
    map2: np.ndarray  # uint16, shape (dst_h, dst_w)
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int


def intrinsics_matrix(width: int, height: int, fov_v_deg: float) -> np.ndarray:
    """3x3 pinhole intrinsics for square pixels with principal point at pixel center."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image dimensions {w}x{h}")
    fov = float(fov_v_deg)
    if not math.isfinite(fov) or not (0.0 < fov < 180.0):
        raise ValueError(f"fov_v_deg must be in (0, 180), got {fov_v_deg!r}")
    f = (float(h) * 0.5) / math.tan(math.radians(fov) * 0.5)
    cx = (float(w) - 1.0) * 0.5
    cy = (float(h) - 1.0) * 0.5
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_rotation_cam_to_veh(
    yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0
) -> np.ndarray:
    """3x3 orthonormal rotation from camera (+x right, +y down, +z fwd) to GVD vehicle (+X right, +Y fwd, +Z up)."""
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    roll = math.radians(float(roll_deg))

    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sr, cr = math.sin(roll), math.cos(roll)

    forward = np.array([sy * cp, cy * cp, sp], dtype=np.float64)
    right0 = np.array([cy, -sy, 0.0], dtype=np.float64)
    down0 = np.array([sy * sp, cy * sp, -cp], dtype=np.float64)

    right = right0 * cr + down0 * sr
    down = -right0 * sr + down0 * cr
    return np.column_stack((right, down, forward))


def build_warp_lut(
    src_pose: CamPose,
    dst_pose: CamPose,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> WarpLUT:
    """Build a static fixed-point remap LUT mapping ``src_pose`` -> ``dst_pose``."""
    import cv2

    sw, sh, dw, dh = int(src_w), int(src_h), int(dst_w), int(dst_h)
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        raise ValueError(f"invalid warp dimensions src={sw}x{sh} dst={dw}x{dh}")

    K_src = intrinsics_matrix(sw, sh, src_pose.fov_v_deg)
    K_dst = intrinsics_matrix(dw, dh, dst_pose.fov_v_deg)
    K_dst_inv = np.linalg.inv(K_dst)

    R_src = camera_rotation_cam_to_veh(src_pose.yaw_deg, src_pose.pitch_deg, src_pose.roll_deg)
    R_dst = camera_rotation_cam_to_veh(dst_pose.yaw_deg, dst_pose.pitch_deg, dst_pose.roll_deg)

    # Pure rotational homography: dst pixel -> dst ray -> veh ray -> src ray -> src pixel
    H = K_src @ (R_src.T @ R_dst) @ K_dst_inv

    us, vs = np.meshgrid(
        np.arange(dw, dtype=np.float64),
        np.arange(dh, dtype=np.float64),
    )
    x = H[0, 0] * us + H[0, 1] * vs + H[0, 2]
    y = H[1, 0] * us + H[1, 1] * vs + H[1, 2]
    w = H[2, 0] * us + H[2, 1] * vs + H[2, 2]

    valid = np.isfinite(w) & (w > 1e-6)
    safe_w = np.where(valid, w, 1.0)
    u_s = np.where(valid, x / safe_w, -2.0)
    v_s = np.where(valid, y / safe_w, -2.0)

    # Guard int16 conversion against extreme coordinates from grazing rays.
    in_bounds = (
        valid
        & np.isfinite(u_s)
        & np.isfinite(v_s)
        & (u_s >= -2.0)
        & (u_s <= float(sw) + 1.0)
        & (v_s >= -2.0)
        & (v_s <= float(sh) + 1.0)
    )
    map_x = np.where(in_bounds, u_s, -2.0).astype(np.float32)
    map_y = np.where(in_bounds, v_s, -2.0).astype(np.float32)
    map1, map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    return WarpLUT(
        map1=np.ascontiguousarray(map1),
        map2=np.ascontiguousarray(map2),
        src_w=sw,
        src_h=sh,
        dst_w=dw,
        dst_h=dh,
    )


def _as_bgr_u8(img: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(img)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        ch = int(arr.shape[-1])
        if ch == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif ch > 3:
            arr = np.ascontiguousarray(arr[:, :, :3])
        elif ch != 3:
            raise ValueError(f"expected 1, 3, or >=4 channels for BGR image, got shape {arr.shape}")
    else:
        raise ValueError(f"expected 2-D or 3-D image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if arr.dtype.kind == "f":
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def warp_frame(img: np.ndarray, lut: WarpLUT) -> np.ndarray:
    """Apply a precomputed ``WarpLUT`` to a BGR uint8 frame."""
    import cv2

    arr = _as_bgr_u8(img)
    sh, sw = int(arr.shape[0]), int(arr.shape[1])
    if sw != lut.src_w or sh != lut.src_h:
        raise ValueError(f"frame shape {sw}x{sh} does not match LUT src {lut.src_w}x{lut.src_h}")
    out = cv2.remap(
        arr,
        lut.map1,
        lut.map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return np.ascontiguousarray(out)


def poses_from_camera_config(
    cfg: Mapping[str, Any] | None = None,
    *,
    model: str | None = None,
) -> dict[str, CamPose]:
    """Read per-camera ``CamPose`` records from ``config/cameras.yaml`` (optionally with vehicle overrides)."""
    if cfg is None:
        from python.sensors.cameras import load_camera_config

        cfg = load_camera_config()
    if model is not None:
        from python.sensors.rig_overrides import rig_for_model

        cfg = rig_for_model(cfg, model)

    out: dict[str, CamPose] = {}
    for spec in (cfg or {}).get("cameras") or []:
        if not isinstance(spec, Mapping):
            continue
        cid = str(spec.get("id") or "").strip()
        if cid not in CANONICAL_POSES:
            continue
        base = CANONICAL_POSES[cid]
        out[cid] = CamPose(
            yaw_deg=float(spec.get("yaw_deg", base.yaw_deg)),
            pitch_deg=float(spec.get("pitch_deg", base.pitch_deg)),
            roll_deg=float(spec.get("roll_deg", 0.0)),
            fov_v_deg=float(spec.get("fov_v", base.fov_v_deg)),
        )
    for cid, base in CANONICAL_POSES.items():
        out.setdefault(cid, base)
    return out


class CanonicalWarpRig:
    """Per-camera static LUT cache mapping source rig poses to canonical virtual poses."""

    def __init__(
        self,
        src_poses: Mapping[str, CamPose],
        dst_poses: Mapping[str, CamPose] | None = None,
    ) -> None:
        self.src_poses: dict[str, CamPose] = dict(src_poses)
        self.dst_poses: dict[str, CamPose] = dict(CANONICAL_POSES if dst_poses is None else dst_poses)
        self._luts: dict[tuple[str, int, int, int, int], WarpLUT] = {}

    @classmethod
    def from_camera_config(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        model: str | None = None,
        dst_poses: Mapping[str, CamPose] | None = None,
    ) -> "CanonicalWarpRig":
        return cls(poses_from_camera_config(cfg, model=model), dst_poses=dst_poses)

    def get_lut(
        self,
        cam_id: str,
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
    ) -> WarpLUT:
        cid = "main" if cam_id == "cam_main" else str(cam_id)
        key = (cid, int(src_w), int(src_h), int(dst_w), int(dst_h))
        lut = self._luts.get(key)
        if lut is not None:
            return lut
        if cid not in self.src_poses or cid not in self.dst_poses:
            raise KeyError(f"unknown camera id for canonical warp: {cam_id!r}")
        lut = build_warp_lut(
            self.src_poses[cid],
            self.dst_poses[cid],
            src_w=int(src_w),
            src_h=int(src_h),
            dst_w=int(dst_w),
            dst_h=int(dst_h),
        )
        self._luts[key] = lut
        return lut

    def warp_frame(
        self,
        cam_id: str,
        img: np.ndarray,
        dst_w: int,
        dst_h: int,
    ) -> np.ndarray:
        arr = _as_bgr_u8(img)
        sh, sw = int(arr.shape[0]), int(arr.shape[1])
        lut = self.get_lut(cam_id, sw, sh, int(dst_w), int(dst_h))
        return warp_frame(arr, lut)


_DEFAULT_RIG: CanonicalWarpRig | None = None


def default_canonical_rig() -> CanonicalWarpRig:
    """Cached base-rig -> canonical-pose warp table (deterministic across live and cache)."""
    global _DEFAULT_RIG
    if _DEFAULT_RIG is None:
        _DEFAULT_RIG = CanonicalWarpRig.from_camera_config()
    return _DEFAULT_RIG
