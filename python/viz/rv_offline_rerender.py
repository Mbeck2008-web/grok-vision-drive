"""Opt-in Offline Reality View Clip-Bundle Re-Renderer & Temporal Coherence CLI.

Default OFF (`RerenderConfig.enabled=False`, CLI requires `--enable`).
Pure OpenCV + NumPy + stdlib + `#385` support-mask constants (`python.data.rv_support_mask`).
Zero torch/diffusers at import time, zero VRAM when disabled, zero safety/actuation/heartbeat imports,
zero `#389`/`#392` imports.

Core guarantees:
1. Standalone loader compatible with `#389` clip-bundle manifests (`gvd.rv_clip_bundle` v1 & v2)
   with strict path-traversal & SHA-256 verification, optional v2 `gbuffer.npz` loading
   (`sky_tunnel_mask`, `normal_cam`, `alpha_support`, `bev_mem_proj`, `flow_2d`), plus direct
   raw BeamNG clip loading.
2. Hard zero-residual sky lock (`sky_mask` / depth sentinel -> bit-for-bit identical output,
   `sky_pixel_max_drift == 0.0`) and optional `tunnel_alpha` fade lock so faded overhead
   obstacles are never un-faded.
3. Hard seen-pixel lock via `#385` depth-support mask (`support == SUPPORT_MEASURED (0)`)
   for built-in TELEA refiners and pluggable callables when `lock_seen_pixels=True`.
4. Difix3D+ (`nvidia/difix` single-view & `nvidia/difix_ref` multi-view reference-conditioned)
   offline rerender backend with strict pure-FP32 (GTX 1080 Ti Pascal SM 6.1) enforcement,
   <= 11.0 GB offline VRAM guard, explicit live-mode refusal, and deterministic CPU stub backend
   (`difix_stub`) for offline CI/testing.
5. Deterministic PNG sequence, optional MP4 video, and atomic `allow_nan=False` JSON quality report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from python.data.rv_support_mask import (
    MOVING_VALUE,
    SUPPORT_FILLED_MAX,
    SUPPORT_MEASURED,
    SUPPORT_NO_DEPTH,
    valid_depth_mask,
)

BUNDLE_FORMAT = "gvd.rv_clip_bundle"
# Accept both the standalone rerenderer format and the format written by rv_clip_bundle (#389).
ACCEPTED_BUNDLE_FORMATS: tuple[str, ...] = (BUNDLE_FORMAT, "gvd_rv_clip_bundle")
BUNDLE_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION_V2 = 2
SUPPORTED_BUNDLE_SCHEMA_VERSIONS: tuple[int, ...] = (
    BUNDLE_SCHEMA_VERSION,
    BUNDLE_SCHEMA_VERSION_V2,
)
SUPPORTED_TIERS: tuple[str, ...] = ("medium", "large")
SUPPORTED_BACKENDS: tuple[str, ...] = ("telea", "difix", "difix_stub")

OFFLINE_MAX_VRAM_GB: float = 11.0
DIFIX_ALLOWED_DTYPES: tuple[str, ...] = ("fp32",)
DIFIX_ALLOWED_MODES: tuple[str, ...] = ("offline",)
DIFIX_REF_SOURCES: tuple[str, ...] = ("auto", "prev_frame", "camera", "explicit")
DIFIX_DEFAULT_PROMPT: str = "remove degradation"
DIFIX_MODEL_IDS: tuple[str, ...] = ("nvidia/difix", "nvidia/difix_ref")
SKY_DEPTH_SENTINEL_M: float = 290.0
_MAX_IMAGE_DIM: int = 16384
_REF_PIXELS_960X540: float = 960.0 * 540.0


class RvRerenderError(ValueError):
    """Raised on invalid bundle, configuration, frame, budget, or callable contract."""


@dataclass(frozen=True)
class DifixModelSpec:
    """Verified Pascal SM 6.1 FP32 specification for a Difix3D+ offline rerender model."""

    model_id: str
    requires_ref: bool
    active_params_m: float
    weights_fp32_gb: float
    runtime_overhead_gb: float
    act_vram_gb_960: float
    nfe_steps: int = 1
    default_prompt: str = DIFIX_DEFAULT_PROMPT
    license_name: str = "NVIDIA License (non-commercial research)"


DIFIX_MODEL_SPECS: dict[str, DifixModelSpec] = {
    "nvidia/difix": DifixModelSpec(
        model_id="nvidia/difix",
        requires_ref=False,
        active_params_m=950.2,
        weights_fp32_gb=3.80,
        runtime_overhead_gb=0.54,
        act_vram_gb_960=2.55,  # 3.80 + 0.54 + 2.55 = 6.89 GB at 960x540 FP32
        nfe_steps=1,
    ),
    "nvidia/difix_ref": DifixModelSpec(
        model_id="nvidia/difix_ref",
        requires_ref=True,
        active_params_m=950.2,
        weights_fp32_gb=3.80,
        runtime_overhead_gb=0.54,
        act_vram_gb_960=3.95,  # 3.80 + 0.54 + 3.95 = 8.29 GB at 960x540 FP32
        nfe_steps=1,
    ),
}


def _require_strict_int(val: Any, name: str, *, min_val: int = 1, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise RvRerenderError(f"{name} must be an integer, got {val!r}")
    if val < min_val:
        raise RvRerenderError(f"{name} must be >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise RvRerenderError(f"{name} must be <= {max_val}, got {val!r}")
    return int(val)


def _require_strict_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RvRerenderError(f"{name} must be a finite number, got {val!r}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise RvRerenderError(f"{name} overflows float: {val!r}") from exc
    if not math.isfinite(out):
        raise RvRerenderError(f"{name} must be finite, got {val!r}")
    return out


def get_difix_model_spec(model_id: str) -> DifixModelSpec:
    """Return verified Difix3D+ model spec or fail closed on unknown model IDs."""
    if not isinstance(model_id, str) or model_id not in DIFIX_MODEL_SPECS:
        raise RvRerenderError(
            f"unsupported Difix model_id {model_id!r}; expected one of {DIFIX_MODEL_IDS}"
        )
    return DIFIX_MODEL_SPECS[model_id]


def estimate_difix_vram_gb(
    model_id: str,
    width: int,
    height: int,
    *,
    dtype: str = "fp32",
) -> float:
    """Estimate peak pure-FP32 VRAM (GB) for Difix3D+ on GTX 1080 Ti (Pascal SM 6.1)."""
    spec = get_difix_model_spec(model_id)
    if not isinstance(dtype, str) or dtype not in DIFIX_ALLOWED_DTYPES:
        raise RvRerenderError(
            f"Difix offline rerender requires strict pure-FP32 dtype in {DIFIX_ALLOWED_DTYPES} "
            f"(Pascal SM 6.1 has no Tensor Cores and FP16/BF16 is NaN-prone); got {dtype!r}"
        )
    w = _require_strict_int(width, "width", min_val=1, max_val=_MAX_IMAGE_DIM)
    h = _require_strict_int(height, "height", min_val=1, max_val=_MAX_IMAGE_DIM)
    scale = (float(w) * float(h)) / _REF_PIXELS_960X540
    est = spec.weights_fp32_gb + spec.runtime_overhead_gb + (spec.act_vram_gb_960 * scale)
    return round(est, 4)


def validate_difix_vram_budget(
    model_id: str,
    width: int,
    height: int,
    *,
    dtype: str = "fp32",
    max_vram_gb: float = OFFLINE_MAX_VRAM_GB,
    mode: str = "offline",
) -> float:
    """Enforce offline-only mode, pure-FP32 dtype, and <= 11.0 GB VRAM cap."""
    if not isinstance(mode, str) or mode not in DIFIX_ALLOWED_MODES:
        raise RvRerenderError(
            f"Difix rerender tier is offline-only (allowed modes: {DIFIX_ALLOWED_MODES}); "
            f"refusing mode={mode!r} to protect live <=4.0 GB vision VRAM budget"
        )
    cap = _require_strict_finite_float(max_vram_gb, "max_vram_gb")
    if cap <= 0.0:
        raise RvRerenderError(f"max_vram_gb must be > 0, got {max_vram_gb!r}")
    if cap > OFFLINE_MAX_VRAM_GB:
        raise RvRerenderError(
            f"max_vram_gb={cap:.2f} exceeds hard offline GTX 1080 Ti cap {OFFLINE_MAX_VRAM_GB:.2f} GB"
        )
    est = estimate_difix_vram_gb(model_id, width, height, dtype=dtype)
    if est > cap:
        raise RvRerenderError(
            f"estimated pure-FP32 VRAM {est:.2f} GB for {model_id!r} at {width}x{height} "
            f"exceeds offline VRAM budget {cap:.2f} GB"
        )
    return est


@dataclass(frozen=True)
class DifixConfig:
    """Validated configuration for the Difix3D+ offline rerender backend."""

    model_id: str = "nvidia/difix"
    dtype: str = "fp32"
    mode: str = "offline"
    max_vram_gb: float = OFFLINE_MAX_VRAM_GB
    prompt: str = DIFIX_DEFAULT_PROMPT
    ref_source: str = "auto"
    ref_camera: str = "main"
    allow_stub_fallback: bool = False
    device: str = "cuda:0"
    lock_seen_pixels: bool = False

    def validate(self) -> None:
        get_difix_model_spec(self.model_id)
        if not isinstance(self.dtype, str) or self.dtype not in DIFIX_ALLOWED_DTYPES:
            raise RvRerenderError(
                f"Difix dtype must be one of {DIFIX_ALLOWED_DTYPES} (pure FP32), got {self.dtype!r}"
            )
        if not isinstance(self.mode, str) or self.mode not in DIFIX_ALLOWED_MODES:
            raise RvRerenderError(
                f"Difix mode must be one of {DIFIX_ALLOWED_MODES} (offline-only), got {self.mode!r}"
            )
        cap = _require_strict_finite_float(self.max_vram_gb, "max_vram_gb")
        if cap <= 0.0 or cap > OFFLINE_MAX_VRAM_GB:
            raise RvRerenderError(
                f"max_vram_gb must be in (0.0, {OFFLINE_MAX_VRAM_GB}], got {self.max_vram_gb!r}"
            )
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise RvRerenderError("Difix prompt must be a non-empty string")
        if self.ref_source not in DIFIX_REF_SOURCES:
            raise RvRerenderError(
                f"unsupported difix ref_source {self.ref_source!r}; expected one of {DIFIX_REF_SOURCES}"
            )
        if not isinstance(self.ref_camera, str) or not self.ref_camera.strip():
            raise RvRerenderError("difix ref_camera must be a non-empty string")
        if not isinstance(self.device, str) or not self.device.strip():
            raise RvRerenderError("difix device must be a non-empty string")


@dataclass(frozen=True)
class RerenderConfig:
    """Configuration for offline Reality View re-rendering (default OFF)."""

    enabled: bool = False
    tier: str = "medium"
    camera: str = "main"
    temporal_alpha: float = 0.35
    inpaint_radius: int = 3
    write_png: bool = True
    write_video: bool = False
    video_fps: float = 5.0
    verify_checksums: bool = True
    max_frames: int | None = None
    backend: str = "telea"
    difix_model: str = "nvidia/difix"
    difix_dtype: str = "fp32"
    difix_mode: str = "offline"
    difix_max_vram_gb: float = OFFLINE_MAX_VRAM_GB
    difix_prompt: str = DIFIX_DEFAULT_PROMPT
    difix_ref_source: str = "auto"
    difix_ref_camera: str = "main"
    difix_allow_stub_fallback: bool = False
    difix_device: str = "cuda:0"
    lock_seen_pixels: bool = True
    sky_depth_sentinel_m: float = SKY_DEPTH_SENTINEL_M

    def to_difix_config(self) -> DifixConfig:
        return DifixConfig(
            model_id=self.difix_model,
            dtype=self.difix_dtype,
            mode=self.difix_mode,
            max_vram_gb=self.difix_max_vram_gb,
            prompt=self.difix_prompt,
            ref_source=self.difix_ref_source,
            ref_camera=self.difix_ref_camera,
            allow_stub_fallback=self.difix_allow_stub_fallback,
            device=self.difix_device,
            lock_seen_pixels=self.lock_seen_pixels,
        )

    def validate(self) -> None:
        if self.tier not in SUPPORTED_TIERS:
            raise RvRerenderError(f"unsupported tier {self.tier!r}; expected one of {SUPPORTED_TIERS}")
        if self.backend not in SUPPORTED_BACKENDS:
            raise RvRerenderError(
                f"unsupported backend {self.backend!r}; expected one of {SUPPORTED_BACKENDS}"
            )
        if not isinstance(self.camera, str) or not self.camera.strip():
            raise RvRerenderError("camera must be a non-empty string")
        alpha_v = _require_strict_finite_float(self.temporal_alpha, "temporal_alpha")
        if alpha_v < 0.0 or alpha_v > 1.0:
            raise RvRerenderError(f"temporal_alpha must be finite in [0.0, 1.0], got {self.temporal_alpha!r}")
        _require_strict_int(self.inpaint_radius, "inpaint_radius", min_val=1)
        fps_v = _require_strict_finite_float(self.video_fps, "video_fps")
        if fps_v <= 0.0:
            raise RvRerenderError(f"video_fps must be finite and > 0, got {self.video_fps!r}")
        if self.max_frames is not None:
            _require_strict_int(self.max_frames, "max_frames", min_val=1)
        sky_d = _require_strict_finite_float(self.sky_depth_sentinel_m, "sky_depth_sentinel_m")
        if sky_d <= 0.0:
            raise RvRerenderError(f"sky_depth_sentinel_m must be > 0, got {self.sky_depth_sentinel_m!r}")
        if self.backend in ("difix", "difix_stub"):
            self.to_difix_config().validate()


@dataclass
class RerenderInputFrame:
    """One conditioning frame aligned with `#385` support & moving masks and optional v2 G-buffer."""

    frame_index: int
    rgb: np.ndarray  # (H, W, 3) uint8
    support: np.ndarray  # (H, W) uint8 (0=measured, 1..254=filled, 255=no_depth)
    moving: np.ndarray  # (H, W) uint8 (255=moving, 0=static)
    depth_m: np.ndarray | None = None
    sky_mask: np.ndarray | None = None  # (H, W) bool or uint8
    tunnel_alpha: np.ndarray | None = None  # (H, W) float32 in [0, 1]
    ref_rgb: np.ndarray | None = None  # (H, W, 3) uint8 reference view for difix_ref
    gbuffer: dict[str, np.ndarray] | None = None

    def validate(self) -> None:
        if not isinstance(self.rgb, np.ndarray) or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise RvRerenderError(f"rgb must be (H, W, 3) ndarray, got {getattr(self.rgb, 'shape', None)}")
        if self.rgb.dtype != np.uint8:
            raise RvRerenderError(f"rgb must be uint8, got {self.rgb.dtype}")
        h, w = self.rgb.shape[:2]
        if h < 1 or w < 1:
            raise RvRerenderError(f"rgb must be non-empty, got shape {self.rgb.shape}")
        if not isinstance(self.support, np.ndarray) or self.support.shape != (h, w) or self.support.dtype != np.uint8:
            raise RvRerenderError(
                f"support must be ({h}, {w}) uint8, got {getattr(self.support, 'shape', None)} {getattr(self.support, 'dtype', None)}"
            )
        if not isinstance(self.moving, np.ndarray) or self.moving.shape != (h, w) or self.moving.dtype != np.uint8:
            raise RvRerenderError(
                f"moving must be ({h}, {w}) uint8, got {getattr(self.moving, 'shape', None)} {getattr(self.moving, 'dtype', None)}"
            )
        if self.depth_m is not None:
            if not isinstance(self.depth_m, np.ndarray) or self.depth_m.shape != (h, w):
                raise RvRerenderError(
                    f"depth_m must be ({h}, {w}) ndarray, got {getattr(self.depth_m, 'shape', None)}"
                )
        if self.sky_mask is not None:
            if (
                not isinstance(self.sky_mask, np.ndarray)
                or self.sky_mask.shape != (h, w)
                or self.sky_mask.dtype not in (np.bool_, np.uint8)
            ):
                raise RvRerenderError(
                    f"sky_mask must be ({h}, {w}) bool or uint8, got "
                    f"{getattr(self.sky_mask, 'shape', None)} {getattr(self.sky_mask, 'dtype', None)}"
                )
        if self.tunnel_alpha is not None:
            if not isinstance(self.tunnel_alpha, np.ndarray) or self.tunnel_alpha.shape != (h, w):
                raise RvRerenderError(
                    f"tunnel_alpha must be ({h}, {w}) ndarray, got {getattr(self.tunnel_alpha, 'shape', None)}"
                )
            ta = self.tunnel_alpha.astype(np.float32, copy=False)
            if not bool(np.all(np.isfinite(ta))) or float(ta.min()) < 0.0 or float(ta.max()) > 1.0:
                raise RvRerenderError("tunnel_alpha must be finite and within [0.0, 1.0]")
        if self.ref_rgb is not None:
            if (
                not isinstance(self.ref_rgb, np.ndarray)
                or self.ref_rgb.shape != (h, w, 3)
                or self.ref_rgb.dtype != np.uint8
            ):
                raise RvRerenderError(
                    f"ref_rgb must be ({h}, {w}, 3) uint8, got "
                    f"{getattr(self.ref_rgb, 'shape', None)} {getattr(self.ref_rgb, 'dtype', None)}"
                )


@dataclass
class LoadedClipSequence:
    """Loaded frame sequence from either a `#389` clip bundle (v1/v2) or raw BeamNG clip."""

    clip_id: str
    camera: str
    source_kind: str  # "bundle" | "beamng_clip"
    frames: list[RerenderInputFrame]
    manifest: dict[str, Any] | None = None
    schema_version: int | None = None


@dataclass
class FrameQualityMetrics:
    frame_index: int
    seen_pixels: int
    hole_pixels: int
    seen_max_drift: float
    seen_mean_drift: float
    hole_fill_pct: float
    flicker_after: float | None = None
    sky_pixels: int = 0
    sky_max_drift: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "seen_pixels": int(self.seen_pixels),
            "hole_pixels": int(self.hole_pixels),
            "seen_max_drift": float(self.seen_max_drift),
            "seen_mean_drift": float(self.seen_mean_drift),
            "hole_fill_pct": float(self.hole_fill_pct),
            "flicker_after": None if self.flicker_after is None else float(self.flicker_after),
            "sky_pixels": int(self.sky_pixels),
            "sky_max_drift": float(self.sky_max_drift),
        }


@dataclass
class RerenderReport:
    clip_id: str
    source_kind: str
    camera: str
    tier: str
    enabled: bool
    skipped: bool
    frame_count: int
    seen_pixel_max_drift: float
    seen_pixel_mean_drift: float
    hole_fill_pct: float
    temporal_flicker_before: float
    temporal_flicker_after: float
    temporal_flicker_global: float
    output_pngs: list[str] = field(default_factory=list)
    output_video: str | None = None
    per_frame: list[FrameQualityMetrics] = field(default_factory=list)
    backend: str = "telea"
    difix_model: str | None = None
    estimated_vram_gb: float | None = None
    sky_pixel_max_drift: float = 0.0
    bundle_schema_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "source_kind": self.source_kind,
            "camera": self.camera,
            "tier": self.tier,
            "backend": self.backend,
            "difix_model": self.difix_model,
            "estimated_vram_gb": None if self.estimated_vram_gb is None else float(self.estimated_vram_gb),
            "bundle_schema_version": self.bundle_schema_version,
            "enabled": bool(self.enabled),
            "skipped": bool(self.skipped),
            "frame_count": int(self.frame_count),
            "seen_pixel_max_drift": float(self.seen_pixel_max_drift),
            "seen_pixel_mean_drift": float(self.seen_pixel_mean_drift),
            "sky_pixel_max_drift": float(self.sky_pixel_max_drift),
            "hole_fill_pct": float(self.hole_fill_pct),
            "temporal_flicker_before": float(self.temporal_flicker_before),
            "temporal_flicker_after": float(self.temporal_flicker_after),
            "temporal_flicker_global": float(self.temporal_flicker_global),
            "output_pngs": list(self.output_pngs),
            "output_video": self.output_video,
            "per_frame": [m.to_dict() for m in self.per_frame],
        }


TierCallable = Callable[[RerenderInputFrame, np.ndarray | None, RerenderConfig], np.ndarray]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_bundle_path(root: Path, rel_posix: str) -> Path:
    if not isinstance(rel_posix, str) or not rel_posix or rel_posix.startswith("/") or "\\" in rel_posix:
        raise RvRerenderError(f"invalid manifest relative path: {rel_posix!r}")
    if len(rel_posix) >= 2 and rel_posix[1] == ":" and rel_posix[0].isascii() and rel_posix[0].isalpha():
        raise RvRerenderError(f"drive-letter path forbidden: {rel_posix!r}")
    parts = Path(rel_posix).parts
    if any(p in ("", ".", "..") for p in parts):
        raise RvRerenderError(f"path traversal forbidden in manifest: {rel_posix!r}")
    root_res = root.resolve()
    target = (root_res / rel_posix).resolve()
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise RvRerenderError(f"manifest path escapes bundle root: {rel_posix!r}") from exc
    return target


def _check_max_frames(max_frames: int | None) -> None:
    if max_frames is None:
        return
    if isinstance(max_frames, bool):
        raise RvRerenderError(f"max_frames must be an integer >= 1 when set, got {max_frames!r}")
    try:
        bad = int(max_frames) < 1
    except (TypeError, ValueError) as exc:
        raise RvRerenderError(f"max_frames must be an integer >= 1 when set, got {max_frames!r}") from exc
    if bad:
        raise RvRerenderError(f"max_frames must be >= 1 when set, got {max_frames!r}")


_EXPECTED_SUPPORT_REF_SCHEMA: dict[str, int] = {
    "measured": int(SUPPORT_MEASURED),
    "filled_max": int(SUPPORT_FILLED_MAX),
    "no_depth": int(SUPPORT_NO_DEPTH),
    "moving": int(MOVING_VALUE),
}


def _validate_support_ref_schema(schema: Any) -> None:
    """If manifest.support_ref_schema is present it must match the #385 rv_support_mask constants."""
    if not isinstance(schema, dict):
        raise RvRerenderError(f"manifest invalid support_ref_schema: {schema!r}")
    for key, expected in _EXPECTED_SUPPORT_REF_SCHEMA.items():
        if key not in schema:
            raise RvRerenderError(f"support_ref_schema missing key {key!r}")
        val = schema[key]
        if isinstance(val, bool) or not isinstance(val, int) or val != expected:
            raise RvRerenderError(f"support_ref_schema[{key!r}]={val!r} does not match #385 constant {expected}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RvRerenderError(f"failed to serialize JSON (non-finite or invalid value): {exc}") from exc
    data = encoded.encode("utf-8") + b"\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _extract_gbuffer_rel(row: dict[str, Any], ridx: int, files_map: dict[str, Any]) -> str | None:
    """Return relative posix path to optional v2 per-frame gbuffer.npz, if present."""
    gb_entry = row.get("gbuffer")
    if gb_entry is not None:
        if isinstance(gb_entry, str):
            return gb_entry
        if isinstance(gb_entry, dict) and isinstance(gb_entry.get("file"), str):
            return gb_entry["file"]
        raise RvRerenderError(f"poses.json frame row {ridx} has invalid gbuffer entry: {gb_entry!r}")
    fidx = row.get("frame_index")
    if isinstance(fidx, int) and not isinstance(fidx, bool) and fidx >= 0:
        default_rel = f"frames/f{fidx:06d}_gbuffer.npz"
        if default_rel in files_map:
            return default_rel
    return None


def _load_v2_gbuffer(
    gb_path: Path,
    gb_rel: str,
    h: int,
    w: int,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    """Load optional clip-bundle v2 gbuffer.npz (Brief Section 4.5)."""
    expected_channels = {
        "normal_cam": 3,
        "alpha_support": 2,
        "sky_tunnel_mask": 2,
        "bev_mem_proj": 4,
        "flow_2d": 2,
    }
    sky_mask: np.ndarray | None = None
    tunnel_alpha: np.ndarray | None = None
    gbuffer: dict[str, np.ndarray] = {}
    try:
        with np.load(gb_path, allow_pickle=False) as npz:
            for key in npz.files:
                arr = np.array(npz[key], copy=True)
                if key in expected_channels:
                    ch = expected_channels[key]
                    if arr.shape != (h, w, ch):
                        raise RvRerenderError(
                            f"gbuffer {gb_rel!r} array {key!r} shape {arr.shape} != {(h, w, ch)}"
                        )
                gbuffer[key] = arr
    except RvRerenderError:
        raise
    except Exception as exc:
        raise RvRerenderError(f"failed to load gbuffer file {gb_rel!r}: {type(exc).__name__}: {exc}") from exc

    if "sky_tunnel_mask" in gbuffer:
        st = gbuffer["sky_tunnel_mask"]
        if st.dtype != np.uint8:
            raise RvRerenderError(f"gbuffer {gb_rel!r} sky_tunnel_mask must be uint8, got {st.dtype}")
        sky_mask = (st[:, :, 0] > 0).astype(np.bool_)
        tunnel_alpha = (st[:, :, 1].astype(np.float32) / 255.0).clip(0.0, 1.0)
    return sky_mask, tunnel_alpha, gbuffer


def load_bundle_frames(
    bundle_dir: str | Path,
    *,
    camera: str = "main",
    ref_camera: str | None = None,
    verify_checksums: bool = True,
    max_frames: int | None = None,
) -> LoadedClipSequence:
    """Standalone loader compatible with `#389` clip-bundle v1 & v2 manifests and `#385` masks."""
    _check_max_frames(max_frames)
    root = Path(bundle_dir)
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise RvRerenderError(f"missing manifest.json in {root}")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RvRerenderError(f"invalid manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise RvRerenderError(f"manifest.json must be a JSON object, got {type(manifest).__name__}")

    bundle_format = manifest.get("format")
    if not isinstance(bundle_format, str) or bundle_format not in ACCEPTED_BUNDLE_FORMATS:
        raise RvRerenderError(f"unexpected bundle format: {bundle_format!r}")
    sv = manifest.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv not in SUPPORTED_BUNDLE_SCHEMA_VERSIONS:
        raise RvRerenderError(
            f"unsupported schema_version: {sv!r}; expected one of {SUPPORTED_BUNDLE_SCHEMA_VERSIONS}"
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raise RvRerenderError("manifest missing non-empty 'files' checksum table")
    if "support_ref_schema" in manifest:
        _validate_support_ref_schema(manifest["support_ref_schema"])

    for rel, expected_sha in files_map.items():
        fpath = _safe_bundle_path(root, rel)
        if not fpath.is_file():
            raise RvRerenderError(f"bundle file missing: {rel}")
        if verify_checksums:
            actual = _sha256_file(fpath)
            if actual != expected_sha:
                raise RvRerenderError(f"checksum mismatch for {rel}: expected {expected_sha}, got {actual}")

    poses_path = _safe_bundle_path(root, "poses.json")
    if not poses_path.is_file():
        raise RvRerenderError("bundle missing poses.json")
    if verify_checksums and "poses.json" not in files_map:
        raise RvRerenderError("'poses.json' is not listed in manifest['files'] (checksum bypass)")
    try:
        poses_obj = json.loads(poses_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise RvRerenderError(f"invalid poses.json: {exc}") from exc
    pose_rows = poses_obj.get("frames") if isinstance(poses_obj, dict) else None
    frame_count = manifest.get("frame_count", -1)
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise RvRerenderError(f"manifest.frame_count must be an integer, got {frame_count!r}")
    if not isinstance(pose_rows, list) or len(pose_rows) != int(frame_count):
        raise RvRerenderError("poses.json frame count does not match manifest.frame_count")

    # Require every referenced conditioning & v2 gbuffer artifact to be safe and checksummed.
    for ridx, row in enumerate(pose_rows):
        if not isinstance(row, dict):
            raise RvRerenderError(f"poses.json frame row {ridx} is not an object")
        cond_all = row.get("conditioning") or {}
        if not isinstance(cond_all, dict):
            raise RvRerenderError(f"poses.json frame row {ridx} has invalid conditioning")
        for cam_name, entry in cond_all.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                raise RvRerenderError(f"poses.json frame row {ridx} camera {cam_name!r} has invalid conditioning entry")
            ref_rel = entry["file"]
            _safe_bundle_path(root, ref_rel)
            if verify_checksums and ref_rel not in files_map:
                raise RvRerenderError(
                    f"referenced artifact {ref_rel!r} is not listed in manifest['files'] (checksum bypass)"
                )
        if sv == BUNDLE_SCHEMA_VERSION_V2:
            gb_rel = _extract_gbuffer_rel(row, ridx, files_map)
            if gb_rel is not None:
                _safe_bundle_path(root, gb_rel)
                if verify_checksums and gb_rel not in files_map:
                    raise RvRerenderError(
                        f"referenced v2 gbuffer {gb_rel!r} is not listed in manifest['files'] (checksum bypass)"
                    )

    limit = len(pose_rows) if max_frames is None else min(len(pose_rows), int(max_frames))
    frames: list[RerenderInputFrame] = []
    for ridx, row in enumerate(pose_rows[:limit]):
        cond_map = row.get("conditioning") or {}
        if camera not in cond_map:
            raise RvRerenderError(f"camera {camera!r} missing from bundle frame {row.get('frame_index')}")
        try:
            cond_rel = cond_map[camera]["file"]
        except (KeyError, TypeError) as exc:
            raise RvRerenderError(f"invalid conditioning entry for camera {camera!r}") from exc
        cond_path = _safe_bundle_path(root, cond_rel)
        if not cond_path.is_file():
            raise RvRerenderError(f"missing conditioning file {cond_rel!r}")
        sky_mask: np.ndarray | None = None
        tunnel_alpha: np.ndarray | None = None
        gbuffer: dict[str, np.ndarray] | None = None
        try:
            with np.load(cond_path, allow_pickle=False) as npz:
                rgb = np.array(npz["rgb"], dtype=np.uint8, copy=True)
                support = np.array(npz["support"], dtype=np.uint8, copy=True)
                moving = (
                    np.array(npz["moving"], dtype=np.uint8, copy=True)
                    if "moving" in npz.files
                    else np.zeros(support.shape, dtype=np.uint8)
                )
                depth_m = np.array(npz["depth_m"], dtype=np.float32, copy=True) if "depth_m" in npz.files else None
                if "sky_mask" in npz.files:
                    sky_mask = np.array(npz["sky_mask"], copy=True).astype(np.bool_)
        except RvRerenderError:
            raise
        except Exception as exc:
            raise RvRerenderError(f"failed to load conditioning file {cond_rel!r}: {type(exc).__name__}: {exc}") from exc

        h, w = rgb.shape[:2]
        if sv == BUNDLE_SCHEMA_VERSION_V2:
            gb_rel = _extract_gbuffer_rel(row, ridx, files_map)
            if gb_rel is not None:
                gb_path = _safe_bundle_path(root, gb_rel)
                if not gb_path.is_file():
                    raise RvRerenderError(f"missing v2 gbuffer file {gb_rel!r}")
                gb_sky, gb_tunnel, gbuffer = _load_v2_gbuffer(gb_path, gb_rel, h, w)
                if gb_sky is not None:
                    sky_mask = gb_sky if sky_mask is None else (sky_mask | gb_sky)
                tunnel_alpha = gb_tunnel

        ref_rgb: np.ndarray | None = None
        if ref_camera is not None:
            if ref_camera == camera:
                ref_rgb = rgb.copy()
            else:
                if ref_camera not in cond_map:
                    raise RvRerenderError(
                        f"reference camera {ref_camera!r} missing from bundle frame {row.get('frame_index')}"
                    )
                ref_rel = cond_map[ref_camera]["file"]
                ref_path = _safe_bundle_path(root, ref_rel)
                if not ref_path.is_file():
                    raise RvRerenderError(f"missing reference conditioning file {ref_rel!r}")
                try:
                    with np.load(ref_path, allow_pickle=False) as rnpz:
                        ref_rgb = np.array(rnpz["rgb"], dtype=np.uint8, copy=True)
                except Exception as exc:
                    raise RvRerenderError(
                        f"failed to load reference camera {ref_camera!r} from {ref_rel!r}: {exc}"
                    ) from exc

        try:
            fidx = int(row["frame_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RvRerenderError(f"poses.json row missing/invalid frame_index: {exc}") from exc
        fr = RerenderInputFrame(
            frame_index=fidx,
            rgb=rgb,
            support=support,
            moving=moving,
            depth_m=depth_m,
            sky_mask=sky_mask,
            tunnel_alpha=tunnel_alpha,
            ref_rgb=ref_rgb,
            gbuffer=gbuffer,
        )
        fr.validate()
        frames.append(fr)

    if not frames:
        raise RvRerenderError(f"bundle {root} contains no frames")
    return LoadedClipSequence(
        clip_id=str(manifest.get("clip_id", root.name)),
        camera=camera,
        source_kind="bundle",
        frames=frames,
        manifest=manifest,
        schema_version=sv,
    )


def load_beamng_clip_frames(
    clip_dir: str | Path,
    *,
    camera: str = "main",
    ref_camera: str | None = None,
    max_frames: int | None = None,
) -> LoadedClipSequence:
    """Load frames directly from a recorded BeamNG clip directory (`state.jsonl` + `raw/`)."""
    _check_max_frames(max_frames)
    root = Path(clip_dir)
    state_path = root / "state.jsonl"
    if not state_path.is_file():
        raise RvRerenderError(f"missing state.jsonl in BeamNG clip dir {root}")

    rows: list[dict[str, Any]] = []
    with state_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise RvRerenderError(f"invalid state.jsonl line in {root}: {exc}") from exc
            if max_frames is not None and len(rows) >= int(max_frames):
                break
    if not rows:
        raise RvRerenderError(f"state.jsonl is empty in {root}")

    frames: list[RerenderInputFrame] = []
    depth_key = f"{camera}_depth"
    for idx, row in enumerate(rows):
        cams = row.get("cams") or {}
        cam_entry = cams.get(camera)
        if not isinstance(cam_entry, dict) or not cam_entry.get("file"):
            raise RvRerenderError(f"camera {camera!r} missing in state.jsonl row {idx}")
        img_path = _safe_bundle_path(root, cam_entry["file"])
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RvRerenderError(f"failed to read image {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        ref_rgb: np.ndarray | None = None
        if ref_camera is not None:
            if ref_camera == camera:
                ref_rgb = rgb.copy()
            else:
                ref_entry = cams.get(ref_camera)
                if not isinstance(ref_entry, dict) or not ref_entry.get("file"):
                    raise RvRerenderError(f"reference camera {ref_camera!r} missing in state.jsonl row {idx}")
                ref_path = _safe_bundle_path(root, ref_entry["file"])
                ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                if ref_bgr is None:
                    raise RvRerenderError(f"failed to read reference image {ref_path}")
                ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)

        depth_m: np.ndarray | None = None
        support = np.full((h, w), SUPPORT_MEASURED, dtype=np.uint8)
        depth_entry = cams.get(depth_key)
        if isinstance(depth_entry, dict) and depth_entry.get("file"):
            dpath = _safe_bundle_path(root, depth_entry["file"])
            if dpath.is_file():
                raw_d = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
                if raw_d is None:
                    raise RvRerenderError(f"failed to read depth image {dpath}")
                if raw_d.ndim != 2:
                    raise RvRerenderError(f"depth PNG must be single-channel 2D, got shape {raw_d.shape} in {dpath}")
                if raw_d.shape[:2] == (h, w):
                    depth_m = raw_d.astype(np.float32) / 100.0
                    valid, _ = valid_depth_mask(depth_m, zero_is_invalid=True)
                    support = np.where(valid, SUPPORT_MEASURED, SUPPORT_NO_DEPTH).astype(np.uint8)
                else:
                    raise RvRerenderError(f"depth PNG shape {raw_d.shape[:2]} != image shape {(h, w)} in {dpath}")

        moving = np.zeros((h, w), dtype=np.uint8)
        fr = RerenderInputFrame(
            frame_index=int(row.get("i", idx)),
            rgb=rgb,
            support=support,
            moving=moving,
            depth_m=depth_m,
            ref_rgb=ref_rgb,
        )
        fr.validate()
        frames.append(fr)

    return LoadedClipSequence(
        clip_id=root.name,
        camera=camera,
        source_kind="beamng_clip",
        frames=frames,
        manifest=None,
        schema_version=None,
    )


def load_clip_sequence(
    source_dir: str | Path,
    *,
    camera: str = "main",
    ref_camera: str | None = None,
    verify_checksums: bool = True,
    max_frames: int | None = None,
) -> LoadedClipSequence:
    """Auto-detect `#389` clip bundle v1/v2 (`manifest.json`) vs raw BeamNG clip (`state.jsonl`)."""
    root = Path(source_dir)
    if (root / "manifest.json").is_file():
        return load_bundle_frames(
            root,
            camera=camera,
            ref_camera=ref_camera,
            verify_checksums=verify_checksums,
            max_frames=max_frames,
        )
    if (root / "state.jsonl").is_file():
        return load_beamng_clip_frames(
            root,
            camera=camera,
            ref_camera=ref_camera,
            max_frames=max_frames,
        )
    raise RvRerenderError(f"source {root} has neither manifest.json nor state.jsonl")


def resolve_sky_mask(
    frame: RerenderInputFrame,
    *,
    far_depth_m: float = SKY_DEPTH_SENTINEL_M,
) -> np.ndarray:
    """Resolve (H, W) bool sky mask from explicit frame.sky_mask or far-depth sky sentinel."""
    frame.validate()
    far_d = _require_strict_finite_float(far_depth_m, "far_depth_m")
    if far_d <= 0.0:
        raise RvRerenderError(f"far_depth_m must be > 0, got {far_depth_m!r}")
    h, w = frame.rgb.shape[:2]
    if frame.sky_mask is not None:
        return (frame.sky_mask != 0).astype(np.bool_)
    if frame.depth_m is not None:
        d = frame.depth_m.astype(np.float32, copy=False)
        # #389 bundles store sky / no-return depth as NaN. Lock all non-finite and far depths.
        # Finite zero depth remains a refillable no-depth hole, not sky.
        return ~np.isfinite(d) | (d >= far_d)
    return np.zeros((h, w), dtype=np.bool_)


def enforce_sky_lock(
    input_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    sky_mask: np.ndarray,
) -> np.ndarray:
    """Hard zero-residual sky lock: sky pixels remain bit-for-bit identical to input_rgb."""
    if not isinstance(candidate_rgb, np.ndarray) or candidate_rgb.shape != input_rgb.shape:
        raise RvRerenderError(
            f"candidate output shape {getattr(candidate_rgb, 'shape', None)} != input shape {input_rgb.shape}"
        )
    if candidate_rgb.dtype != np.uint8:
        raise RvRerenderError(f"candidate output dtype must be uint8, got {candidate_rgb.dtype}")
    h, w = input_rgb.shape[:2]
    if (
        not isinstance(sky_mask, np.ndarray)
        or sky_mask.shape != (h, w)
        or sky_mask.dtype not in (np.bool_, np.uint8)
    ):
        raise RvRerenderError(
            f"sky_mask must be ({h}, {w}) bool or uint8, got "
            f"{getattr(sky_mask, 'shape', None)} {getattr(sky_mask, 'dtype', None)}"
        )
    mask_b = sky_mask != 0
    if not bool(np.any(mask_b)):
        return candidate_rgb
    return np.where(mask_b[:, :, None], input_rgb, candidate_rgb).astype(np.uint8, copy=False)


def apply_tunnel_fade_lock(
    input_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    tunnel_alpha: np.ndarray | None,
    sky_mask: np.ndarray,
) -> np.ndarray:
    """Gate residual refinement by tunnel_alpha in [0, 1] and enforce hard zero-residual sky lock."""
    locked = enforce_sky_lock(input_rgb, candidate_rgb, sky_mask)
    if tunnel_alpha is None:
        return locked
    h, w = input_rgb.shape[:2]
    if not isinstance(tunnel_alpha, np.ndarray) or tunnel_alpha.shape != (h, w):
        raise RvRerenderError(
            f"tunnel_alpha must be ({h}, {w}) ndarray, got {getattr(tunnel_alpha, 'shape', None)}"
        )
    ta = tunnel_alpha.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(ta))) or float(ta.min()) < 0.0 or float(ta.max()) > 1.0:
        raise RvRerenderError("tunnel_alpha must be finite and in [0.0, 1.0]")
    non_sky = (sky_mask == 0).astype(np.float32)
    gate = (non_sky * ta)[:, :, None]
    raw_f = input_rgb.astype(np.float32)
    cand_f = locked.astype(np.float32)
    gated = np.rint(raw_f + gate * (cand_f - raw_f)).clip(0.0, 255.0).astype(np.uint8)
    return enforce_sky_lock(input_rgb, gated, sky_mask)


def enforce_seen_pixel_lock(
    input_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    """Lock all `#385` measured pixels (`support == SUPPORT_MEASURED`) to exact input RGB."""
    if not isinstance(candidate_rgb, np.ndarray) or candidate_rgb.shape != input_rgb.shape:
        raise RvRerenderError(
            f"tier output shape {getattr(candidate_rgb, 'shape', None)} != input shape {input_rgb.shape}"
        )
    if candidate_rgb.dtype != np.uint8:
        raise RvRerenderError(f"tier output dtype must be uint8, got {candidate_rgb.dtype}")
    seen_mask = support == SUPPORT_MEASURED
    return np.where(seen_mask[:, :, None], input_rgb, candidate_rgb).astype(np.uint8, copy=False)


class DifixStubBackend:
    """Deterministic pure-NumPy/OpenCV offline stub for nvidia/difix & nvidia/difix_ref.

    Validates identical model registry, pure-FP32, <= 11.0 GB VRAM, offline-only mode, and
    reference-frame contracts as the live Difix3D+ backend without requiring torch, diffusers,
    CUDA, or multi-GB weight downloads.
    """

    def __init__(self, config: DifixConfig) -> None:
        config.validate()
        self.config = config
        self.spec = DIFIX_MODEL_SPECS[config.model_id]
        self.last_estimated_vram_gb: float | None = None

    def rerender_frame(
        self,
        frame: RerenderInputFrame,
        ref_rgb: np.ndarray | None = None,
    ) -> np.ndarray:
        frame.validate()
        h, w = frame.rgb.shape[:2]
        self.last_estimated_vram_gb = validate_difix_vram_budget(
            self.config.model_id,
            w,
            h,
            dtype=self.config.dtype,
            max_vram_gb=self.config.max_vram_gb,
            mode=self.config.mode,
        )
        if self.spec.requires_ref:
            if ref_rgb is None:
                raise RvRerenderError(f"{self.config.model_id!r} requires a reference RGB frame (ref_rgb)")
            if not isinstance(ref_rgb, np.ndarray) or ref_rgb.shape != frame.rgb.shape or ref_rgb.dtype != np.uint8:
                raise RvRerenderError(
                    f"ref_rgb must be {frame.rgb.shape} uint8, got "
                    f"{getattr(ref_rgb, 'shape', None)} {getattr(ref_rgb, 'dtype', None)}"
                )

        # Deterministic edge-preserving detail refinement + hole fill on CPU
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        hole_mask = frame.support != SUPPORT_MEASURED
        if bool(np.any(hole_mask)):
            hole_u8 = np.where(hole_mask, 255, 0).astype(np.uint8)
            bgr = cv2.inpaint(bgr, hole_u8, 3.0, cv2.INPAINT_TELEA)
        smooth_bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=25.0, sigmaSpace=25.0)
        # Subtle deterministic unsharp/detail refinement (produces non-zero delta on textured pixels)
        refined_f = (1.15 * bgr.astype(np.float32) - 0.15 * smooth_bgr.astype(np.float32)).clip(0.0, 255.0)
        refined_rgb = cv2.cvtColor(np.rint(refined_f).astype(np.uint8), cv2.COLOR_BGR2RGB)

        if self.spec.requires_ref and ref_rgb is not None:
            # Multi-view reference anchoring: gently anchor tone/texture toward ref_rgb
            anchored = np.rint(
                0.80 * refined_rgb.astype(np.float32) + 0.20 * ref_rgb.astype(np.float32)
            ).clip(0.0, 255.0).astype(np.uint8)
            refined_rgb = anchored

        return np.ascontiguousarray(refined_rgb, dtype=np.uint8)


def build_difix_backend(
    config: DifixConfig,
    *,
    use_stub: bool = False,
) -> Any:
    """Construct DifixStubBackend or lazily import DifixLiveBackend (zero top-level torch/diffusers)."""
    config.validate()
    if use_stub:
        return DifixStubBackend(config)
    mod = importlib.import_module("python.viz.rv_difix_backend")
    live_cls = getattr(mod, "DifixLiveBackend")
    unavail_cls = getattr(mod, "DifixRuntimeUnavailableError")
    backend = live_cls(config)
    if config.allow_stub_fallback:
        # Probe runtime availability without loading weights: if torch/diffusers/CUDA missing, return stub.
        try:
            torch_mod = importlib.import_module("torch")
            importlib.import_module("diffusers")
            if not bool(torch_mod.cuda.is_available()):
                return DifixStubBackend(config)
        except Exception:
            return DifixStubBackend(config)
    _ = unavail_cls  # keep symbol validated
    return backend


def _resolve_difix_ref_rgb(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None,
    config: RerenderConfig,
) -> np.ndarray | None:
    spec = get_difix_model_spec(config.difix_model)
    if not spec.requires_ref:
        return None
    src = config.difix_ref_source
    if src == "explicit":
        return frame.ref_rgb
    if src == "camera":
        if frame.ref_rgb is None:
            raise RvRerenderError(
                f"difix_ref_source='camera' requires frame.ref_rgb from camera {config.difix_ref_camera!r}"
            )
        return frame.ref_rgb
    if src == "prev_frame":
        return prev_rendered if prev_rendered is not None else frame.ref_rgb
    # "auto": prefer explicit/camera ref_rgb, then prev_rendered, then frame.rgb for frame 0
    if frame.ref_rgb is not None:
        return frame.ref_rgb
    if prev_rendered is not None and prev_rendered.shape == frame.rgb.shape:
        return prev_rendered
    return frame.rgb


def difix_rerender_frame(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None,
    config: RerenderConfig,
    *,
    backend: Any | None = None,
) -> np.ndarray:
    """Run Difix3D+ (live or stub) on one frame with hard sky & tunnel-fade locks."""
    frame.validate()
    config.validate()
    dcfg = config.to_difix_config()
    h, w = frame.rgb.shape[:2]
    validate_difix_vram_budget(
        dcfg.model_id,
        w,
        h,
        dtype=dcfg.dtype,
        max_vram_gb=dcfg.max_vram_gb,
        mode=dcfg.mode,
    )
    be = backend if backend is not None else build_difix_backend(dcfg, use_stub=(config.backend == "difix_stub"))
    ref_rgb = _resolve_difix_ref_rgb(frame, prev_rendered, config)
    candidate = be.rerender_frame(frame, ref_rgb=ref_rgb)

    sky_mask = resolve_sky_mask(frame, far_depth_m=config.sky_depth_sentinel_m)
    out = apply_tunnel_fade_lock(frame.rgb, candidate, frame.tunnel_alpha, sky_mask)
    if config.lock_seen_pixels:
        out = enforce_seen_pixel_lock(frame.rgb, out, frame.support)
    # Re-assert sky lock last so sky residual is mathematically guaranteed == 0.
    return enforce_sky_lock(frame.rgb, out, sky_mask)


def hole_only_temporal_refiner(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None,
    config: RerenderConfig,
) -> np.ndarray:
    """Deterministic hole-only spatial + temporal-coherence baseline refiner."""
    frame.validate()
    config.validate()

    seen_mask = frame.support == SUPPORT_MEASURED
    hole_mask = ~seen_mask
    if not bool(np.any(hole_mask)):
        return frame.rgb.copy()

    hole_u8 = np.where(hole_mask, 255, 0).astype(np.uint8)
    radius = int(config.inpaint_radius) if config.tier == "medium" else max(int(config.inpaint_radius) + 2, 5)

    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, hole_u8, float(radius), cv2.INPAINT_TELEA)
    if config.tier == "large":
        smooth_bgr = cv2.bilateralFilter(inpainted_bgr, d=5, sigmaColor=35.0, sigmaSpace=35.0)
        inpainted_bgr = np.where(hole_mask[:, :, None], smooth_bgr, bgr).astype(np.uint8)
    spatial_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    alpha = float(config.temporal_alpha)
    if prev_rendered is not None and prev_rendered.shape == frame.rgb.shape and alpha > 0.0:
        static_hole = hole_mask & (frame.moving != MOVING_VALUE)
        if bool(np.any(static_hole)):
            blended = np.rint(
                (1.0 - alpha) * spatial_rgb.astype(np.float32) + alpha * prev_rendered.astype(np.float32)
            ).clip(0.0, 255.0).astype(np.uint8)
            spatial_rgb = np.where(static_hole[:, :, None], blended, spatial_rgb).astype(np.uint8)

    if frame.sky_mask is not None or frame.tunnel_alpha is not None:
        explicit_sky = (
            (frame.sky_mask != 0).astype(np.bool_)
            if frame.sky_mask is not None
            else np.zeros(frame.rgb.shape[:2], dtype=np.bool_)
        )
        spatial_rgb = apply_tunnel_fade_lock(frame.rgb, spatial_rgb, frame.tunnel_alpha, explicit_sky)
    return enforce_seen_pixel_lock(frame.rgb, spatial_rgb, frame.support)


def rerender_frame_if_enabled(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None = None,
    config: RerenderConfig | None = None,
    tier_fn: TierCallable | None = None,
    *,
    difix_backend: Any | None = None,
) -> np.ndarray:
    """Default-OFF zero-copy passthrough; runs refiner + hard sky/tunnel/seen locks when enabled."""
    if config is None or not config.enabled:
        return frame.rgb
    frame.validate()
    config.validate()
    if tier_fn is not None:
        candidate = tier_fn(frame, prev_rendered, config)
        if config.backend in ("difix", "difix_stub") or frame.sky_mask is not None or frame.tunnel_alpha is not None:
            sky_mask = (
                resolve_sky_mask(frame, far_depth_m=config.sky_depth_sentinel_m)
                if config.backend in ("difix", "difix_stub")
                else (
                    (frame.sky_mask != 0).astype(np.bool_)
                    if frame.sky_mask is not None
                    else np.zeros(frame.rgb.shape[:2], dtype=np.bool_)
                )
            )
            out = apply_tunnel_fade_lock(frame.rgb, candidate, frame.tunnel_alpha, sky_mask)
            if config.lock_seen_pixels or config.backend == "telea":
                out = enforce_seen_pixel_lock(frame.rgb, out, frame.support)
            return enforce_sky_lock(frame.rgb, out, sky_mask)
        return enforce_seen_pixel_lock(frame.rgb, candidate, frame.support)
    if config.backend in ("difix", "difix_stub"):
        return difix_rerender_frame(frame, prev_rendered, config, backend=difix_backend)
    return hole_only_temporal_refiner(frame, prev_rendered, config)


def run_offline_rerender(
    source_dir: str | Path,
    out_dir: str | Path,
    config: RerenderConfig | None = None,
    tier_fn: TierCallable | None = None,
) -> RerenderReport:
    """Run opt-in offline re-rendering over a `#389` bundle (v1/v2) or raw BeamNG clip."""
    cfg = config if config is not None else RerenderConfig()
    cfg.validate()
    if not cfg.enabled:
        return RerenderReport(
            clip_id=Path(source_dir).name,
            source_kind="none",
            camera=cfg.camera,
            tier=cfg.tier,
            backend=cfg.backend,
            difix_model=cfg.difix_model if cfg.backend in ("difix", "difix_stub") else None,
            estimated_vram_gb=None,
            bundle_schema_version=None,
            enabled=False,
            skipped=True,
            frame_count=0,
            seen_pixel_max_drift=0.0,
            seen_pixel_mean_drift=0.0,
            sky_pixel_max_drift=0.0,
            hole_fill_pct=0.0,
            temporal_flicker_before=0.0,
            temporal_flicker_after=0.0,
            temporal_flicker_global=0.0,
        )

    need_ref_cam: str | None = None
    if cfg.backend in ("difix", "difix_stub"):
        spec = get_difix_model_spec(cfg.difix_model)
        if spec.requires_ref and cfg.difix_ref_source == "camera":
            need_ref_cam = cfg.difix_ref_camera

    seq = load_clip_sequence(
        source_dir,
        camera=cfg.camera,
        ref_camera=need_ref_cam,
        verify_checksums=cfg.verify_checksums,
        max_frames=cfg.max_frames,
    )

    est_vram_gb: float | None = None
    difix_backend: Any | None = None
    if cfg.backend in ("difix", "difix_stub") and tier_fn is None:
        h0, w0 = seq.frames[0].rgb.shape[:2]
        est_vram_gb = validate_difix_vram_budget(
            cfg.difix_model,
            w0,
            h0,
            dtype=cfg.difix_dtype,
            max_vram_gb=cfg.difix_max_vram_gb,
            mode=cfg.difix_mode,
        )
        difix_backend = build_difix_backend(
            cfg.to_difix_config(),
            use_stub=(cfg.backend == "difix_stub"),
        )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    frames_out_dir = out_root / "frames"
    if cfg.write_png:
        frames_out_dir.mkdir(parents=True, exist_ok=True)

    video_writer: cv2.VideoWriter | None = None
    video_rel: str | None = None
    if cfg.write_video:
        h0, w0 = seq.frames[0].rgb.shape[:2]
        video_rel = "rerender.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(out_root / video_rel), fourcc, float(cfg.video_fps), (w0, h0))
        if not video_writer.isOpened():
            video_writer.release()
            raise RvRerenderError(f"failed to open video writer for {out_root / video_rel}")

    prev_raw: np.ndarray | None = None
    prev_out: np.ndarray | None = None
    output_pngs: list[str] = []
    per_frame: list[FrameQualityMetrics] = []

    max_seen_drift = 0.0
    max_sky_drift = 0.0
    total_seen_pixels = 0
    total_seen_abs_diff = 0.0
    total_hole_pixels = 0
    total_hole_filled = 0

    flicker_before_vals: list[float] = []
    flicker_after_vals: list[float] = []
    flicker_global_vals: list[float] = []

    try:
        for pos_idx, fr in enumerate(seq.frames):
            rendered = rerender_frame_if_enabled(
                fr,
                prev_rendered=prev_out,
                config=cfg,
                tier_fn=tier_fn,
                difix_backend=difix_backend,
            )

            seen_mask = fr.support == SUPPORT_MEASURED
            hole_mask = ~seen_mask
            sky_mask = resolve_sky_mask(fr, far_depth_m=cfg.sky_depth_sentinel_m)
            seen_cnt = int(np.count_nonzero(seen_mask))
            hole_cnt = int(np.count_nonzero(hole_mask))
            sky_cnt = int(np.count_nonzero(sky_mask))

            if seen_cnt > 0:
                diff_seen = np.abs(rendered[seen_mask].astype(np.float64) - fr.rgb[seen_mask].astype(np.float64))
                f_max_drift = float(diff_seen.max())
                f_mean_drift = float(diff_seen.mean())
                max_seen_drift = max(max_seen_drift, f_max_drift)
                total_seen_pixels += seen_cnt
                total_seen_abs_diff += float(diff_seen.sum()) / 3.0
            else:
                f_max_drift = 0.0
                f_mean_drift = 0.0

            if sky_cnt > 0:
                diff_sky = np.abs(rendered[sky_mask].astype(np.float64) - fr.rgb[sky_mask].astype(np.float64))
                f_sky_drift = float(diff_sky.max())
                max_sky_drift = max(max_sky_drift, f_sky_drift)
            else:
                f_sky_drift = 0.0

            if hole_cnt > 0:
                filled_cnt = int(np.count_nonzero(np.any(rendered[hole_mask] > 0, axis=1)))
                f_hole_fill_pct = 100.0 * float(filled_cnt) / float(hole_cnt)
                total_hole_pixels += hole_cnt
                total_hole_filled += filled_cnt
            else:
                f_hole_fill_pct = 100.0

            f_flicker_after: float | None = None
            if prev_out is not None and prev_raw is not None and prev_out.shape == rendered.shape:
                g_diff = float(np.abs(rendered.astype(np.float64) - prev_out.astype(np.float64)).mean())
                flicker_global_vals.append(g_diff)
                if hole_cnt > 0:
                    fb = float(np.abs(fr.rgb[hole_mask].astype(np.float64) - prev_raw[hole_mask].astype(np.float64)).mean())
                    fa = float(np.abs(rendered[hole_mask].astype(np.float64) - prev_out[hole_mask].astype(np.float64)).mean())
                    flicker_before_vals.append(fb)
                    flicker_after_vals.append(fa)
                    f_flicker_after = fa

            bgr_out = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
            if cfg.write_png:
                rel = f"frames/f{pos_idx:06d}.png"
                ok = cv2.imwrite(str(out_root / rel), bgr_out)
                if not ok:
                    raise RvRerenderError(f"failed to write PNG {out_root / rel}")
                output_pngs.append(rel)
            if video_writer is not None:
                if rendered.shape[:2] != (h0, w0):
                    raise RvRerenderError(
                        f"frame {pos_idx} size {tuple(rendered.shape[:2])} != video size {(h0, w0)}; "
                        "all frames must share one (H, W) when write_video=True"
                    )
                video_writer.write(bgr_out)

            per_frame.append(
                FrameQualityMetrics(
                    frame_index=fr.frame_index,
                    seen_pixels=seen_cnt,
                    hole_pixels=hole_cnt,
                    seen_max_drift=f_max_drift,
                    seen_mean_drift=f_mean_drift,
                    hole_fill_pct=f_hole_fill_pct,
                    flicker_after=f_flicker_after,
                    sky_pixels=sky_cnt,
                    sky_max_drift=f_sky_drift,
                )
            )
            prev_raw = fr.rgb
            prev_out = rendered
    finally:
        if video_writer is not None:
            video_writer.release()

    mean_seen_drift = (total_seen_abs_diff / float(total_seen_pixels)) if total_seen_pixels > 0 else 0.0
    overall_hole_fill = (100.0 * float(total_hole_filled) / float(total_hole_pixels)) if total_hole_pixels > 0 else 100.0

    report = RerenderReport(
        clip_id=seq.clip_id,
        source_kind=seq.source_kind,
        camera=cfg.camera,
        tier=cfg.tier,
        backend=cfg.backend,
        difix_model=cfg.difix_model if cfg.backend in ("difix", "difix_stub") else None,
        estimated_vram_gb=est_vram_gb,
        bundle_schema_version=seq.schema_version,
        enabled=True,
        skipped=False,
        frame_count=len(seq.frames),
        seen_pixel_max_drift=max_seen_drift,
        seen_pixel_mean_drift=mean_seen_drift,
        sky_pixel_max_drift=max_sky_drift,
        hole_fill_pct=overall_hole_fill,
        temporal_flicker_before=float(np.mean(flicker_before_vals)) if flicker_before_vals else 0.0,
        temporal_flicker_after=float(np.mean(flicker_after_vals)) if flicker_after_vals else 0.0,
        temporal_flicker_global=float(np.mean(flicker_global_vals)) if flicker_global_vals else 0.0,
        output_pngs=output_pngs,
        output_video=video_rel,
        per_frame=per_frame,
    )
    _write_json_atomic(out_root / "quality_report.json", report.to_dict())
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Opt-in Offline Reality View Clip-Bundle Re-Renderer & Temporal Coherence CLI (default OFF)."
    )
    p.add_argument("--source", required=True, help="Path to #389 clip bundle dir (v1/v2) or BeamNG clip dir.")
    p.add_argument("--out", required=True, help="Output directory for PNGs, optional video, and quality_report.json.")
    p.add_argument("--enable", action="store_true", default=False, help="Opt-in switch (default OFF).")
    p.add_argument("--tier", choices=SUPPORTED_TIERS, default="medium", help="Offline refinement tier.")
    p.add_argument("--backend", choices=SUPPORTED_BACKENDS, default="telea", help="Offline rerender backend.")
    p.add_argument("--difix-model", choices=DIFIX_MODEL_IDS, default="nvidia/difix", help="Difix3D+ model ID.")
    p.add_argument("--difix-dtype", default="fp32", help="Difix compute dtype (strictly fp32 on GTX 1080 Ti).")
    p.add_argument("--difix-mode", default="offline", help="Execution mode (strictly offline).")
    p.add_argument("--difix-max-vram-gb", type=float, default=OFFLINE_MAX_VRAM_GB, help="Offline VRAM cap in GB (<= 11.0).")
    p.add_argument("--difix-ref-source", choices=DIFIX_REF_SOURCES, default="auto", help="Reference frame source for difix_ref.")
    p.add_argument("--difix-ref-camera", default="main", help="Reference camera name when --difix-ref-source=camera.")
    p.add_argument("--difix-allow-stub-fallback", action="store_true", default=False, help="Allow stub fallback if CUDA/weights absent.")
    p.add_argument("--unlock-seen-pixels", action="store_true", default=False, help="Allow Difix to refine non-sky seen pixels (sky stays locked).")
    p.add_argument("--camera", default="main", help="Camera ID to re-render.")
    p.add_argument("--temporal-alpha", type=float, default=0.35, help="Temporal blend weight in [0, 1] for static holes.")
    p.add_argument("--inpaint-radius", type=int, default=3, help="Spatial hole-inpaint radius (>= 1).")
    p.add_argument("--no-png", action="store_true", default=False, help="Skip writing PNG sequence.")
    p.add_argument("--video", action="store_true", default=False, help="Also write rerender.mp4.")
    p.add_argument("--video-fps", type=float, default=5.0, help="Video FPS when --video is enabled.")
    p.add_argument("--no-verify-checksums", action="store_true", default=False, help="Skip SHA-256 verification.")
    p.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    cfg = RerenderConfig(
        enabled=bool(args.enable),
        tier=str(args.tier),
        backend=str(args.backend),
        difix_model=str(args.difix_model),
        difix_dtype=str(args.difix_dtype),
        difix_mode=str(args.difix_mode),
        difix_max_vram_gb=float(args.difix_max_vram_gb),
        difix_ref_source=str(args.difix_ref_source),
        difix_ref_camera=str(args.difix_ref_camera),
        difix_allow_stub_fallback=bool(args.difix_allow_stub_fallback),
        lock_seen_pixels=not bool(args.unlock_seen_pixels),
        camera=str(args.camera),
        temporal_alpha=float(args.temporal_alpha),
        inpaint_radius=int(args.inpaint_radius),
        write_png=not bool(args.no_png),
        write_video=bool(args.video),
        video_fps=float(args.video_fps),
        verify_checksums=not bool(args.no_verify_checksums),
        max_frames=args.max_frames,
    )
    run_offline_rerender(args.source, args.out, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
