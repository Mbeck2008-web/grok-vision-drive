"""Opt-in Offline Reality View Clip-Bundle Re-Renderer & Temporal Coherence CLI.

Default OFF (`RerenderConfig.enabled=False`, CLI requires `--enable`).
Pure OpenCV + NumPy + stdlib + `#385` support-mask constants (`python.data.rv_support_mask`).
Zero torch, zero VRAM, zero safety/actuation/heartbeat imports, zero `#389`/`#392` imports.

Core guarantees:
1. Standalone loader compatible with `#389` clip-bundle manifests (`gvd.rv_clip_bundle` v1)
   with strict path-traversal & SHA-256 verification, plus direct raw BeamNG clip loading.
2. Hard seen-pixel lock via `#385` depth-support mask (`support == SUPPORT_MEASURED (0)`):
   for both built-in refiners and pluggable `medium`/`large` callables, seen pixels are
   mathematically locked to the input frame (`seen_pixel_max_drift == 0.0`,
   `seen_pixel_mean_drift == 0.0`). Only true holes / unseen pixels (`support != 0`) are filled.
3. Moving-object ghosting guard: hole pixels tagged `moving == MOVING_VALUE (255)` are
   inpainted spatially only and never temporally blended from the previous frame.
4. Deterministic PNG sequence, optional MP4 video, and atomic JSON quality report
   (`temporal_flicker_before`, `temporal_flicker_after`, `hole_fill_pct`, `seen_pixel_max_drift`).
"""
from __future__ import annotations

import argparse
import hashlib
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
BUNDLE_SCHEMA_VERSION = 1
SUPPORTED_TIERS: tuple[str, ...] = ("medium", "large")


class RvRerenderError(ValueError):
    """Raised on invalid bundle, configuration, frame, or callable contract."""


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

    def validate(self) -> None:
        if self.tier not in SUPPORTED_TIERS:
            raise RvRerenderError(f"unsupported tier {self.tier!r}; expected one of {SUPPORTED_TIERS}")
        if not isinstance(self.camera, str) or not self.camera.strip():
            raise RvRerenderError("camera must be a non-empty string")
        alpha_v = float(self.temporal_alpha)
        if not math.isfinite(alpha_v) or alpha_v < 0.0 or alpha_v > 1.0:
            raise RvRerenderError(f"temporal_alpha must be finite in [0.0, 1.0], got {self.temporal_alpha!r}")
        if int(self.inpaint_radius) < 1:
            raise RvRerenderError(f"inpaint_radius must be >= 1, got {self.inpaint_radius!r}")
        if not math.isfinite(float(self.video_fps)) or float(self.video_fps) <= 0.0:
            raise RvRerenderError(f"video_fps must be finite and > 0, got {self.video_fps!r}")
        if self.max_frames is not None and int(self.max_frames) < 1:
            raise RvRerenderError(f"max_frames must be >= 1 when set, got {self.max_frames!r}")


@dataclass
class RerenderInputFrame:
    """One conditioning frame aligned with `#385` support & moving masks."""

    frame_index: int
    rgb: np.ndarray  # (H, W, 3) uint8
    support: np.ndarray  # (H, W) uint8 (0=measured, 1..254=filled, 255=no_depth)
    moving: np.ndarray  # (H, W) uint8 (255=moving, 0=static)
    depth_m: np.ndarray | None = None

    def validate(self) -> None:
        if not isinstance(self.rgb, np.ndarray) or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise RvRerenderError(f"rgb must be (H, W, 3) ndarray, got {getattr(self.rgb, 'shape', None)}")
        if self.rgb.dtype != np.uint8:
            raise RvRerenderError(f"rgb must be uint8, got {self.rgb.dtype}")
        h, w = self.rgb.shape[:2]
        if not isinstance(self.support, np.ndarray) or self.support.shape != (h, w) or self.support.dtype != np.uint8:
            raise RvRerenderError(
                f"support must be ({h}, {w}) uint8, got {getattr(self.support, 'shape', None)} {getattr(self.support, 'dtype', None)}"
            )
        if not isinstance(self.moving, np.ndarray) or self.moving.shape != (h, w) or self.moving.dtype != np.uint8:
            raise RvRerenderError(
                f"moving must be ({h}, {w}) uint8, got {getattr(self.moving, 'shape', None)} {getattr(self.moving, 'dtype', None)}"
            )


@dataclass
class LoadedClipSequence:
    """Loaded frame sequence from either a `#389` clip bundle or raw BeamNG clip."""

    clip_id: str
    camera: str
    source_kind: str  # "bundle" | "beamng_clip"
    frames: list[RerenderInputFrame]
    manifest: dict[str, Any] | None = None


@dataclass
class FrameQualityMetrics:
    frame_index: int
    seen_pixels: int
    hole_pixels: int
    seen_max_drift: float
    seen_mean_drift: float
    hole_fill_pct: float
    flicker_after: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "seen_pixels": int(self.seen_pixels),
            "hole_pixels": int(self.hole_pixels),
            "seen_max_drift": float(self.seen_max_drift),
            "seen_mean_drift": float(self.seen_mean_drift),
            "hole_fill_pct": float(self.hole_fill_pct),
            "flicker_after": None if self.flicker_after is None else float(self.flicker_after),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "source_kind": self.source_kind,
            "camera": self.camera,
            "tier": self.tier,
            "enabled": bool(self.enabled),
            "skipped": bool(self.skipped),
            "frame_count": int(self.frame_count),
            "seen_pixel_max_drift": float(self.seen_pixel_max_drift),
            "seen_pixel_mean_drift": float(self.seen_pixel_mean_drift),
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
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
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


def load_bundle_frames(
    bundle_dir: str | Path,
    *,
    camera: str = "main",
    verify_checksums: bool = True,
    max_frames: int | None = None,
) -> LoadedClipSequence:
    """Standalone loader compatible with `#389` clip-bundle manifests and `#385` masks."""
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

    if manifest.get("format") != BUNDLE_FORMAT:
        raise RvRerenderError(f"unexpected bundle format: {manifest.get('format')!r}")
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise RvRerenderError(f"unsupported schema_version: {manifest.get('schema_version')!r}")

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
    # Every artifact this loader reads must be checksummed: omitting it from manifest["files"]
    # must not bypass verify_checksums=True.
    if verify_checksums and "poses.json" not in files_map:
        raise RvRerenderError("'poses.json' is not listed in manifest['files'] (checksum bypass)")
    try:
        poses_obj = json.loads(poses_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:  # json.JSONDecodeError is a ValueError
        raise RvRerenderError(f"invalid poses.json: {exc}") from exc
    pose_rows = poses_obj.get("frames") if isinstance(poses_obj, dict) else None
    frame_count = manifest.get("frame_count", -1)
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise RvRerenderError(f"manifest.frame_count must be an integer, got {frame_count!r}")
    if not isinstance(pose_rows, list) or len(pose_rows) != int(manifest.get("frame_count", -1)):
        raise RvRerenderError("poses.json frame count does not match manifest.frame_count")

    # Require every referenced conditioning artifact (all cameras, all rows) to be listed.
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

    limit = len(pose_rows) if max_frames is None else min(len(pose_rows), int(max_frames))
    frames: list[RerenderInputFrame] = []
    for row in pose_rows[:limit]:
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
        except RvRerenderError:
            raise
        except Exception as exc:  # KeyError (missing rgb/support), OSError, corrupt zip/npz, bad dtype
            raise RvRerenderError(f"failed to load conditioning file {cond_rel!r}: {type(exc).__name__}: {exc}") from exc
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
    )


def load_beamng_clip_frames(
    clip_dir: str | Path,
    *,
    camera: str = "main",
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
        )
        fr.validate()
        frames.append(fr)

    return LoadedClipSequence(
        clip_id=root.name,
        camera=camera,
        source_kind="beamng_clip",
        frames=frames,
        manifest=None,
    )


def load_clip_sequence(
    source_dir: str | Path,
    *,
    camera: str = "main",
    verify_checksums: bool = True,
    max_frames: int | None = None,
) -> LoadedClipSequence:
    """Auto-detect `#389` clip bundle (`manifest.json`) vs raw BeamNG clip (`state.jsonl`)."""
    root = Path(source_dir)
    if (root / "manifest.json").is_file():
        return load_bundle_frames(
            root,
            camera=camera,
            verify_checksums=verify_checksums,
            max_frames=max_frames,
        )
    if (root / "state.jsonl").is_file():
        return load_beamng_clip_frames(root, camera=camera, max_frames=max_frames)
    raise RvRerenderError(f"source {root} has neither manifest.json nor state.jsonl")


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


def hole_only_temporal_refiner(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None,
    config: RerenderConfig,
) -> np.ndarray:
    """Deterministic hole-only spatial + temporal-coherence baseline refiner.

    - Leaves seen pixels (`support == SUPPORT_MEASURED`) untouched.
    - Fills only hole/unseen pixels (`support != SUPPORT_MEASURED`) via OpenCV Telea inpainting
      (with `tier == "large"` adding a second-pass edge-preserving bilateral smooth on hole pixels).
    - Applies temporal coherence blending ONLY on static holes (`moving != MOVING_VALUE`)
      when `prev_rendered` is available and matches shape.

    Note: this built-in refiner is a *static-camera pixel-index* baseline. Temporal blending
    compares the previous rendered frame at the same pixel index `(y, x)`; it does not warp by
    ego motion. `frame.depth_m` and the bundle `ego_pose` are loaded/available for pluggable
    `tier_fn` callables (which may do pose/depth warping) and are NOT used for warping here.
    Under camera motion, a non-zero `temporal_alpha` can therefore ghost; use `temporal_alpha=0`
    or a pose-aware `tier_fn` for moving-camera clips.
    """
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

    return enforce_seen_pixel_lock(frame.rgb, spatial_rgb, frame.support)


def rerender_frame_if_enabled(
    frame: RerenderInputFrame,
    prev_rendered: np.ndarray | None = None,
    config: RerenderConfig | None = None,
    tier_fn: TierCallable | None = None,
) -> np.ndarray:
    """Default-OFF zero-copy passthrough; runs refiner + hard seen-pixel lock when enabled."""
    if config is None or not config.enabled:
        return frame.rgb
    frame.validate()
    config.validate()
    if tier_fn is None:
        return hole_only_temporal_refiner(frame, prev_rendered, config)
    candidate = tier_fn(frame, prev_rendered, config)
    return enforce_seen_pixel_lock(frame.rgb, candidate, frame.support)


def run_offline_rerender(
    source_dir: str | Path,
    out_dir: str | Path,
    config: RerenderConfig | None = None,
    tier_fn: TierCallable | None = None,
) -> RerenderReport:
    """Run opt-in offline re-rendering over a `#389` bundle or raw BeamNG clip."""
    cfg = config if config is not None else RerenderConfig()
    cfg.validate()
    if not cfg.enabled:
        return RerenderReport(
            clip_id=Path(source_dir).name,
            source_kind="none",
            camera=cfg.camera,
            tier=cfg.tier,
            enabled=False,
            skipped=True,
            frame_count=0,
            seen_pixel_max_drift=0.0,
            seen_pixel_mean_drift=0.0,
            hole_fill_pct=0.0,
            temporal_flicker_before=0.0,
            temporal_flicker_after=0.0,
            temporal_flicker_global=0.0,
        )

    seq = load_clip_sequence(
        source_dir,
        camera=cfg.camera,
        verify_checksums=cfg.verify_checksums,
        max_frames=cfg.max_frames,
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
    total_seen_pixels = 0
    total_seen_abs_diff = 0.0
    total_hole_pixels = 0
    total_hole_filled = 0

    flicker_before_vals: list[float] = []
    flicker_after_vals: list[float] = []
    flicker_global_vals: list[float] = []

    try:
        for pos_idx, fr in enumerate(seq.frames):
            rendered = rerender_frame_if_enabled(fr, prev_rendered=prev_out, config=cfg, tier_fn=tier_fn)

            seen_mask = fr.support == SUPPORT_MEASURED
            hole_mask = ~seen_mask
            seen_cnt = int(np.count_nonzero(seen_mask))
            hole_cnt = int(np.count_nonzero(hole_mask))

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

            if hole_cnt > 0:
                # Honest fill metric: a hole pixel counts as filled iff its OUTPUT is non-black,
                # i.e. at least one channel > 0. A no-op refiner leaving black (0,0,0) holes
                # untouched therefore scores 0.0%. (Limitation: a legitimately black fill counts
                # as unfilled.)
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
        enabled=True,
        skipped=False,
        frame_count=len(seq.frames),
        seen_pixel_max_drift=max_seen_drift,
        seen_pixel_mean_drift=mean_seen_drift,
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
    p.add_argument("--source", required=True, help="Path to #389 clip bundle dir or BeamNG clip dir.")
    p.add_argument("--out", required=True, help="Output directory for PNGs, optional video, and quality_report.json.")
    p.add_argument("--enable", action="store_true", default=False, help="Opt-in switch (default OFF).")
    p.add_argument("--tier", choices=SUPPORTED_TIERS, default="medium", help="Offline refinement tier.")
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
