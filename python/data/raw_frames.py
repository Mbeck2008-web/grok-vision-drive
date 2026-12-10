"""Lossless per-camera frames, saved as BeamNG returned them.

Nothing in this file resizes, crops, recolours, denoises, or stitches.
Those steps run later, in the trainer loader, on a copy. Ground-truth
labels are a separate ``gt.jsonl``. Debug drawings never touch these files.
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from python.data.binary_io import PNG_SIG, os_binary, write_atomic
from python.data.strip_writer import STRIP_ORDER, compose_strip, read_state_jsonl

# The collector sleeps 0.1 s, so 10 Hz is the planning rate. A slower poll
# shows up in the measured minute line, not in this ceiling.
COLLECT_HZ = 10.0
# PNG size / uint8 size, measured on the 85 real BeamNG frames in
# tests/fixtures/gt_run*.jpg (1336x96 strips). Mean 0.507, worst 0.619.
PNG_RATIO_MEAN = 0.507
PNG_RATIO_MAX = 0.619
# Lane cameras stay at the collect rate. Pillars are slower. Repeaters and
# the rear camera are context, so they are slower still.
CAMERA_HZ = {
    "narrow": 10.0,
    "main": 10.0,
    "wide": 10.0,
    "pillarL": 2.0,
    "pillarR": 2.0,
    "repeatL": 1.0,
    "repeatR": 1.0,
    "rear": 1.0,
}
# Phase stagger, seconds after the schedule's anchor (the first tick of a
# spawn). The 10 Hz cameras take every 0.1 s slot. The slow cameras sit on
# different 0.1 s slots so their frames do not all land on one tick:
# pillarL slots 1 and 6, pillarR 3 and 8, repeatL 0, repeatR 4, rear 7 (of
# the ten slots in a second). A camera not listed starts on the anchor. A
# phase longer than the camera's period wraps (``rates`` can change hz).
CAMERA_PHASE_S = {
    "pillarL": 0.1,
    "pillarR": 0.3,
    "repeatL": 0.0,
    "repeatR": 0.4,
    "rear": 0.7,
}
DRIVERS = ("beamng_ai", "gvd", "human")


def uncompressed_tick_bytes(sizes: list[tuple[int, int, int]]) -> int:
    """Width, height, channels. This is the uint8 size before PNG."""
    total = 0
    for width, height, channels in sizes:
        total += int(width) * int(height) * int(channels)
    return int(total)


def gb_per_hour(tick_bytes: int, hz: float) -> float:
    """GiB per hour, same 1024-based GB the disk lines already print."""
    return float(tick_bytes) * float(hz) * 3600.0 / (1024.0 ** 3)


# Float safety for the phase compares only: a few ulps of a monotonic clock
# that has run for days. Not a slack.
_PHASE_EPS_S = 1e-9


class CameraSchedule:
    """Phase-scheduled capture: each camera's frames sit on a fixed grid.

    Camera ``c`` has phases ``anchor + CAMERA_PHASE_S[c] + n / hz``. The
    anchor is the first tick after ``reset`` (a spawn or level load).

    * A tick serves at most one phase per camera. After a frame the phase
      moves by one period (``next_due += period``); a tick that is a little
      early or late does not move the grid.
    * A phase is served by the tick nearest to it: a tick takes it once the
      phase is due, or when the phase is less than half a tick ahead (half
      the last tick interval, never more than half the camera's period).
      Without that rounding a tick 0.02 s before its phase skips and the
      next tick serves the phase after: on rec5c's tick times that held
      10 Hz cameras at 93.6% of the tick rate.
    * Behind (a slow tick, a long gap): this tick's frame serves the oldest
      owed phase, the other missed phases are dropped, and the next phase is
      the first one after this tick. Missed phases are never made up. The
      next grid phase can still fall on the following tick (a slow camera's
      late frame after a gap, then its on-grid frame); that is one frame,
      not a catch-up run.

    The elapsed check this replaces (``now - last + 1e-4 >= 1/hz``)
    restarted the period at every frame. The 0.1 s tick jitters, 44% of
    rec5c's ticks came in under 0.1 s, and a 10 Hz camera skipped every
    one of them: 5.85 Hz delivered at 8.94 Hz of state rows.
    """

    def __init__(
        self,
        rates: Mapping[str, float] | None = None,
        phases: Mapping[str, float] | None = None,
    ) -> None:
        self.rates = {str(k): float(v) for k, v in (CAMERA_HZ if rates is None else rates).items()}
        self.phases = {str(k): float(v) for k, v in (CAMERA_PHASE_S if phases is None else phases).items()}
        self.reset()

    def reset(self) -> None:
        """Forget the grid. The next tick is the new anchor."""
        self.anchor: float | None = None
        self.next_due: dict[str, float] = {}
        self.prev_tick: float | None = None
        self._undo: dict[str, float | None] = {}

    def _first_due(self, cid: str, period: float) -> float:
        assert self.anchor is not None
        return self.anchor + math.fmod(max(0.0, self.phases.get(cid, 0.0)), period)

    def tick(self, now_s: float, cams: Any) -> list[str]:
        """Cameras whose frame this tick takes. ``now_s`` is monotonic."""
        now = float(now_s)
        if self.anchor is None:
            self.anchor = now
        lead = 0.0 if self.prev_tick is None else max(0.0, now - self.prev_tick) / 2.0
        self.prev_tick = now
        self._undo = {}
        taken: list[str] = []
        for cam in cams:
            cid = str(cam)
            hz = self.rates.get(cid, 0.0)
            if hz <= 0.0:
                continue
            period = 1.0 / hz
            had = self.next_due.get(cid)
            due_at = self._first_due(cid, period) if had is None else had
            if now + min(lead, period / 2.0) + _PHASE_EPS_S < due_at:
                continue
            due_at += period
            if due_at <= now + _PHASE_EPS_S:
                # Behind by whole periods: drop the missed phases.
                due_at += (math.floor((now + _PHASE_EPS_S - due_at) / period) + 1) * period
                while due_at <= now + _PHASE_EPS_S:  # rounding in the floor above
                    due_at += period
            self._undo[cid] = had
            self.next_due[cid] = due_at
            taken.append(cid)
        return taken

    def undo(self, cams: Any = None) -> None:
        """This tick was not written: its phases are still owed to the next tick."""
        for cid, had in list(self._undo.items()):
            if cams is not None and cid not in {str(c) for c in cams}:
                continue
            if had is None:
                self.next_due.pop(cid, None)
            else:
                self.next_due[cid] = had
            self._undo.pop(cid, None)


DEFAULT_CHASE_HZ = 2.0


def chase_hz(spec: Mapping[str, Any] | None = None) -> float:
    """Configured chase-camera rate in Hz. Missing or zero falls back to 2."""
    return float((spec or {}).get("chase_hz") or DEFAULT_CHASE_HZ)


def capture_plan(
    cfg: Mapping[str, Any] | None, ratio: float = PNG_RATIO_MAX, *, gt: bool = False
) -> list[dict[str, Any]]:
    """Per-plane bytes and GB/h: colour at ``CAMERA_HZ`` and a PNG/raw ratio.

    ``gt=False`` is the colour-only plan (the 8 RGB cameras). With ``gt=True``
    (what the collector reports as its disk ceiling) every ``train_gt`` camera
    also writes a ``<cam>_depth`` (uint16) and a
    ``<cam>_sem`` (uint8) plane at its colour rate. Their PNG ratio is not
    measured, so they count at raw size (``png_ratio`` 1.0) as the ceiling.
    An enabled ``chase_camera`` (``--chase-cam``) adds its colour and GT
    planes at ``chase_hz``. The GT gate can only thin GT below this.
    """
    cfg = dict(cfg or {})
    chase_spec = cfg.get("chase_camera")
    chase_on = isinstance(chase_spec, dict) and bool(chase_spec.get("enabled"))
    rows = []

    def _row(cid: str, width: int, height: int, channels: int, bytes_per: int, hz: float, png_ratio: float) -> None:
        raw = int(width) * int(height) * int(channels) * int(bytes_per)
        rows.append(
            {
                "id": cid,
                "width": int(width),
                "height": int(height),
                "channels": int(channels),
                "bytes_per_channel": int(bytes_per),
                "hz": hz,
                "png_ratio": float(png_ratio),
                "uncompressed_bytes": raw,
                "uncompressed_gb_per_hour": gb_per_hour(raw, hz),
                "png_gb_per_hour": gb_per_hour(raw, hz) * float(png_ratio),
            }
        )

    for cam in camera_sidecar(cfg, chase=gt and chase_on):
        cid = str(cam["id"])
        width, height = cam["resolution"]
        if cam.get("recording_only"):
            hz = chase_hz(chase_spec)
        else:
            hz = float(CAMERA_HZ.get(cid, 0.0))
        _row(cid, width, height, 3, 1, hz, float(ratio))
        if gt and cam.get("train_gt"):
            _row(f"{cid}_depth", width, height, 1, 2, hz, 1.0)
            _row(f"{cid}_sem", width, height, 1, 1, hz, 1.0)
    return rows


def plan_totals(rows: list[Mapping[str, Any]]) -> dict[str, float]:
    return {
        "uncompressed_gb_per_hour": sum(float(row["uncompressed_gb_per_hour"]) for row in rows),
        "png_gb_per_hour": sum(float(row["png_gb_per_hour"]) for row in rows),
    }


def describe_raw_disk(tick_bytes: int, hz: float) -> str:
    per_min_mib = float(tick_bytes) * float(hz) * 60.0 / (1024.0 ** 2)
    per_hour = gb_per_hour(tick_bytes, hz)
    mib = float(tick_bytes) / (1024.0 ** 2)
    return (
        f"raw uncompressed {mib:.2f} MiB/tick at {float(hz):.1f} Hz "
        f"= {per_min_mib:.0f} MiB/min ({per_hour:.1f} GB/h)"
    )


# Stored depth planes are planar optical-axis depth (distance along the camera
# forward axis), in cm: ``depth01 * far_m * 100``. Not the length of the ray
# through the pixel. A ground-plane fit on the authentic sgt frame 037126
# separates the two (``python/data/depth_check.py``): planar z fits the road
# to 0.4 cm rms, a ray reading leaves 2 cm and bends the plane. The absolute
# scale (``* far_m``) is still a spot-check item on IQU45.
DEPTH_KIND = "planar_z_cm"
DEPTH_NOTE = (
    "uint16 cm = depth01 * far_m * 100, distance along the camera forward axis (planar z), "
    "not the ray length; ray = z * sqrt(1 + ((u+0.5-cx)/fx)^2 + ((v+0.5-cy)/fy)^2). "
    "Absolute scale vs a surveyed mount: UNVERIFIED (scripts/check_depth_scale.py)."
)
# Cameras that are recorded for offline use only (refinement supervision at a
# viewpoint the car does not have). They are never in CAM_IDS, the strip, or
# any live attach, and every listing that skips training-only GT skips them.
RECORDING_ONLY_CAMS: tuple[str, ...] = ("chase",)


def camera_intrinsics(fov_v: float, resolution: Any) -> dict[str, Any]:
    """Pinhole K derived from the vertical FOV and the image size.

    Square pixels, principal point at the image centre (pixel-edge
    convention: pixel ``u`` spans ``[u, u+1)``, so its centre is ``u + 0.5``),
    no distortion: ``fy = (H/2) / tan(fov_v/2)``, ``fx = fy``. Derived, not a
    calibration; BeamNG renders an ideal pinhole from the same two numbers.
    """
    w, h = int(resolution[0]), int(resolution[1])
    fy = round((h / 2.0) / math.tan(math.radians(float(fov_v)) / 2.0), 6)
    fx = fy
    cx, cy = w / 2.0, h / 2.0
    return {
        "model": "pinhole",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "distortion": None,
        "source": "derived from fov_v and resolution (square pixels, centred principal point); not a calibration",
    }


def _camera_record(
    spec: Mapping[str, Any],
    cid: str,
    origin: Any,
    near_default: Any,
    *,
    rig: str | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from python.sensors.cameras import camera_clip_planes, yaw_pitch_to_dir_up

    pos = list(spec.get("pos_m") or [0.0, 1.2, 1.2])
    pos = [
        float(pos[0]) + float(origin[0]),
        float(pos[1]) + float(origin[1]),
        float(pos[2]) + float(origin[2]),
    ]
    yaw = float(spec.get("yaw_deg") or 0.0)
    pitch = float(spec.get("pitch_deg") or 0.0)
    direction, up = yaw_pitch_to_dir_up(yaw, pitch)
    res = spec.get("live_res") or [640, 480]
    near_m, far_m = camera_clip_planes(spec, cid=cid, defaults={"near_m": near_default})
    fov_v = float(spec.get("fov_v") or 70.0)
    record: dict[str, Any] = {
        "id": cid,
        "pos_m": [float(v) for v in pos],
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "fov_v": fov_v,
        "near_m": float(near_m),
        "far_m": float(far_m),
        "resolution": [int(res[0]), int(res[1])],
        "direction": [float(v) for v in direction],
        "up": [float(v) for v in up],
        "intrinsics": camera_intrinsics(fov_v, res),
        "train_gt": bool(spec.get("train_gt")),
    }
    if record["train_gt"]:
        record["depth_kind"] = DEPTH_KIND
    over = dict((overrides or {}).get(cid) or {})
    record["mount"] = {
        "rig_model": rig,
        # vehicle_override: the per-model mount in cameras.yaml vehicle_overrides
        # (tuned live on that car). yaml_draft: the rig drafted on the etk800.
        "source": "vehicle_override" if over else "yaml_draft",
        "override_keys": sorted(str(k) for k in over),
        "frame": "GVD vehicle frame: +X right, +Y forward, +Z up, metres from the vehicle origin",
    }
    return record


def camera_sidecar(
    cfg: Mapping[str, Any] | None,
    *,
    rig_model: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    chase: bool = False,
) -> list[dict[str, Any]]:
    """Pose and intrinsics from the camera yaml. Not read off the pixels.

    ``rig_model`` / ``overrides`` (``rig_overrides``) say which mount each
    camera got. ``chase`` adds the recording-only chase camera record.
    """
    from python.sensors.cameras import CAM_IDS

    cfg = dict(cfg or {})
    origin = cfg.get("origin_offset") or [0.0, 0.0, 0.0]
    records: list[dict[str, Any]] = []
    for spec in cfg.get("cameras") or []:
        if not isinstance(spec, dict):
            continue
        cid = str(spec.get("id") or "")
        if cid not in CAM_IDS:
            continue
        records.append(
            _camera_record(spec, cid, origin, cfg.get("near_m", 0.05), rig=rig_model, overrides=overrides)
        )
    spec = cfg.get("chase_camera")
    if chase and isinstance(spec, dict) and str(spec.get("id") or "") in RECORDING_ONLY_CAMS:
        rec = _camera_record(spec, str(spec["id"]), origin, cfg.get("near_m", 0.05), rig=rig_model, overrides=None)
        rec["recording_only"] = True
        rec["mount"]["source"] = "chase_yaml"
        records.append(rec)
    return records


def rig_tick_bytes(cfg: Mapping[str, Any] | None, channels: int = 3) -> int:
    sizes = []
    for cam in camera_sidecar(cfg):
        width, height = cam["resolution"]
        sizes.append((int(width), int(height), int(channels)))
    return uncompressed_tick_bytes(sizes)


def frame_nbytes(frames: Mapping[str, Any] | None) -> int:
    total = 0
    for image in (frames or {}).values():
        if isinstance(image, np.ndarray):
            total += int(image.nbytes)
    return int(total)


def load_scene_rows(root: Path | str) -> list[dict[str, Any]]:
    """State lines with ground truth joined from ``gt.jsonl`` when that file exists.

    The join is in memory. Neither file is rewritten.
    """
    root = Path(root)
    rows = read_state_jsonl(root / "state.jsonl")
    # GVD_GT_FILE=gt_painted.jsonl trains on the offline painted-lane relabel
    # without touching the recorded gt.jsonl.
    gt_name = os.environ.get("GVD_GT_FILE") or "gt.jsonl"
    labels = read_state_jsonl(root / gt_name)
    by_index: dict[int, dict[str, Any]] = {}
    for label in labels:
        try:
            by_index[int(label.get("i"))] = label
        except (TypeError, ValueError):
            continue
    if not by_index:
        return rows
    merged: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            label = by_index.get(int(row.get("i")))
        except (TypeError, ValueError):
            label = None
        if isinstance(label, dict) and isinstance(label.get("tech"), dict):
            item["tech"] = label["tech"]
        merged.append(item)
    return merged


# Frames per camera subfolder: ``raw/<cam>/<NNN>/<index>.<ext>``.
#
# FAT32 caps one directory at 65,536 32-byte entries, and ``.`` and ``..``
# take two of them. A name such as ``000123.png`` is a plain 8.3 name, so
# Windows stores it in one entry (lower case is a flag bit), but a driver
# that writes a long-name entry for every lower-case name uses two, which
# caps a folder at 32,767 frames. The ``.tmp`` name of a frame in flight is
# not 8.3 either and takes two entries until it is renamed. 10,000 frames
# is at most 20,002 entries plus the files in flight on any driver, a third
# of the limit. FAT also scans a directory front to back on every create
# and lookup, so a folder of 10,000 is about six times shorter to scan than
# the 57,743-frame camera folders of a long recording. The folder number is
# ``index // RAW_FRAMES_PER_DIR``: frame 123456 is in ``012/``.
RAW_FRAMES_PER_DIR = 10_000


def raw_subdir_name(index: int, per_dir: int | None = None) -> str:
    """Subfolder of one frame index under ``raw/<cam>/``."""
    size = int(per_dir or RAW_FRAMES_PER_DIR)
    return f"{int(index) // size:03d}"


RAW_LAYOUT_FILE = "raw_layout.json"


class RawLayoutError(RuntimeError):
    """A camera folder has numbered subfolders but the recording does not say their size."""


def raw_layout_path(root: Path | str) -> Path:
    return Path(root) / RAW_LAYOUT_FILE


def read_raw_frames_per_dir(root: Path | str) -> int | None:
    """Frames per subfolder stored in ``<root>/raw_layout.json``, or None.

    The writer stores it before the first frame. None is a recording from
    before the subfolders: every frame is flat in ``raw/<cam>/``. A file
    that exists but does not hold a positive whole number is an error.
    """
    path = raw_layout_path(root)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        value = json.loads(text).get("raw_frames_per_dir")
    except (ValueError, AttributeError) as exc:
        raise RawLayoutError(f"{path}: unreadable raw layout ({exc})") from exc
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RawLayoutError(f"{path}: raw_frames_per_dir must be a positive whole number, got {value!r}")
    return int(value)


def _is_numbered_dir(path: Path) -> bool:
    return path.name.isdigit() and path.is_dir()


def _refuse_unsized(root: Path, cam: str) -> RawLayoutError:
    return RawLayoutError(
        f"recording {root}: camera {cam!r} has numbered subfolders under raw/{cam}/ "
        f"but {RAW_LAYOUT_FILE} is missing, so the frames per subfolder are unknown. "
        "Refusing to guess a folder size or read it as a flat recording."
    )


def raw_frame_candidates(raw: Path | str, cam: str, index: int, suffix: str) -> list[Path]:
    """Where a frame can be, computed from the recording's stored folder size.

    With ``raw_layout.json``: ``raw/<cam>/<index // size>/<index>`` first, then
    the flat name (frames a recording held before a new writer appended to
    it). Without it the recording is flat, ``raw/<cam>/<index>``. No folder is
    listed. When the flat frame is missing and the camera folder has a
    ``000/`` or a default-size subfolder for this index, the recording is
    nested with no stored size: that raises ``RawLayoutError``.
    """
    raw = Path(raw)
    folder = raw / str(cam)
    name = f"{int(index):06d}{suffix}"
    flat = folder / name
    per_dir = read_raw_frames_per_dir(raw.parent)
    if per_dir is not None:
        return [folder / raw_subdir_name(index, per_dir) / name, flat]
    if not flat.is_file():
        for sub in ("000", raw_subdir_name(index)):
            if _is_numbered_dir(folder / sub):
                raise _refuse_unsized(raw.parent, str(cam))
    return [flat]


def check_raw_layout(root: Path | str) -> int | None:
    """Stored folder size, or None for a flat recording; raises for nested without a size.

    Lists ``raw/`` and each camera folder once. For whole-recording walks
    (counts, validation); per-frame lookups use ``raw_frame_candidates``.
    """
    root = Path(root)
    per_dir = read_raw_frames_per_dir(root)
    if per_dir is not None:
        return per_dir
    raw = root / "raw"
    if not raw.is_dir():
        return None
    for cam in sorted(raw.iterdir()):
        if not cam.is_dir():
            continue
        with os.scandir(cam) as entries:
            if any(e.name.isdigit() and e.is_dir() for e in entries):
                raise _refuse_unsized(root, cam.name)
    return None


def write_raw_layout(root: Path | str, per_dir: int) -> Path:
    """Store the folder size once, atomically (temp file, verify, rename)."""
    path = raw_layout_path(root)
    payload = {
        "kind": "gvd_raw_layout",
        "raw_frames_per_dir": int(per_dir),
        "path": "raw/<cam>/<index // raw_frames_per_dir as 3 digits>/<index>.<png|npy>",
    }
    # One line, no newline byte: nothing a text-mode write could expand.
    write_atomic(path, json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    return path


def raw_camera_of(path: Path | str) -> str | None:
    """Camera id of a frame under ``raw/`` (or ``raw_repaired/``), either layout."""
    file = Path(path)
    parent = file.parent
    if parent.parent.name in {"raw", "raw_repaired"}:
        return parent.name
    if parent.name.isdigit() and parent.parent.parent.name in {"raw", "raw_repaired"}:
        return parent.parent.name
    return None


def is_raw_frame_path(path: Path | str) -> bool:
    """True for ``raw/<cam>/N.ext`` and ``raw/<cam>/<NNN>/N.ext``."""
    file = Path(path)
    parent = file.parent
    if parent.parent.name == "raw":
        return True
    return parent.name.isdigit() and parent.parent.parent.name == "raw"


def _used_indices(root: Path) -> set[int]:
    used: set[int] = set()
    for row in read_state_jsonl(root / "state.jsonl"):
        try:
            used.add(int(row.get("i")))
        except (TypeError, ValueError):
            continue
    raw = root / "raw"
    if raw.is_dir():
        for path in raw.rglob("*"):
            if path.is_file() and path.stem.isdigit() and path.suffix in {".png", ".npy"}:
                used.add(int(path.stem))
    return used


def _next_index(used: set[int]) -> int:
    n = 0
    while n in used:
        n += 1
    return n


def _write_bytes(path: Path, payload: bytes) -> None:
    """Binary write to ``<name>.tmp``, a signature and size check, then a rename.

    ``binary_io.write_atomic``: a crash mid-write leaves only the ``.tmp``
    (no reader lists it: the suffix is not .png/.npy), never a torn frame
    under the final name. A frame that already exists is never replaced:
    the name is refused up front, as the old exclusive create did.

    ``O_BINARY`` is required. Without it Windows rewrites every ``\\n`` as
    ``\\r\\n`` and the PNG signature becomes ``\\x89PNG\\r\\r\\n\\x1a``.
    """
    if path.exists():
        raise FileExistsError(f"frame {path} already exists; refusing to replace it")
    write_atomic(path, payload)


class _JsonlAppender:
    """One append handle, opened once and kept for the run."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def append(self, line: Mapping[str, Any]) -> None:
        blob = (json.dumps(line, separators=(",", ":")) + "\n").encode("utf-8")
        if self._fd is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(
                str(self.path),
                os.O_CREAT | os.O_APPEND | os.O_WRONLY | os_binary(),
                0o644,
            )
        view = memoryview(blob)
        while view:
            wrote = os.write(self._fd, view)
            if wrote <= 0:
                raise OSError(f"raw state write made no progress: {self.path}")
            view = view[wrote:]

    def close(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            os.close(fd)


def _append_line(path: Path, line: Mapping[str, Any]) -> None:
    """One-shot helper for tests and callers that do not keep a handle."""
    log = _JsonlAppender(Path(path))
    try:
        log.append(line)
    finally:
        log.close()


def encode_cameras(
    frames: Mapping[str, Any] | None,
) -> list[tuple[str, bytes, str, tuple[int, ...], str]]:
    """Lossless bytes for one tick. PNG level 1 for uint8, otherwise ``.npy``."""
    encoded: list[tuple[str, bytes, str, tuple[int, ...], str]] = []
    for cam_id, image in dict(frames or {}).items():
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            continue
        arr = np.ascontiguousarray(image)
        gt_plane = is_train_only_cam(cam_id) and arr.ndim == 2
        png = _gt_png_bytes(arr) if gt_plane else _png_bytes(arr)
        shape = tuple(int(v) for v in arr.shape)
        if png is not None:
            encoded.append((str(cam_id), png, ".png", shape, str(arr.dtype)))
            continue
        import io

        buf = io.BytesIO()
        np.save(buf, arr)
        encoded.append((str(cam_id), buf.getvalue(), ".npy", shape, str(arr.dtype)))
    return encoded


def _png_bytes(arr: np.ndarray) -> bytes | None:
    """Lossless PNG of this uint8 array. None when PNG cannot hold it."""
    if arr.dtype != np.uint8 or arr.ndim not in (2, 3):
        return None
    if arr.ndim == 3 and int(arr.shape[2]) not in (1, 3, 4):
        return None
    import cv2

    # Level 1 is still lossless. The default (3–6) was too slow to hold 10 Hz.
    ok, buf = cv2.imencode(
        ".png",
        np.ascontiguousarray(arr),
        [int(cv2.IMWRITE_PNG_COMPRESSION), 1],
    )
    if not ok:
        return None
    return buf.tobytes()


# Training-only ground truth (depth / semantic) from a camera with
# ``train_gt: true`` in cameras.yaml. Folders are ``raw/<cam>_depth`` and
# ``raw/<cam>_sem``. Driving, inference, and camera listings never read them.
TRAIN_ONLY_SUFFIXES: tuple[str, ...] = ("_depth", "_sem")
DEPTH_CM_MAX = 65535


def train_only_base(cam_id: Any) -> str:
    """``main`` for ``main_depth`` / ``main_sem``; the id itself otherwise."""
    name = str(cam_id or "")
    for sfx in TRAIN_ONLY_SUFFIXES:
        if name.endswith(sfx) and name[: -len(sfx)]:
            return name[: -len(sfx)]
    return name


def is_recording_only_cam(cam_id: Any) -> bool:
    """The chase camera and its depth/sem planes: offline recording only."""
    return train_only_base(cam_id) in RECORDING_ONLY_CAMS


def is_train_only_cam(cam_id: Any) -> bool:
    name = str(cam_id or "")
    if is_recording_only_cam(name):
        return True
    return any(name.endswith(sfx) and name[: -len(sfx)] for sfx in TRAIN_ONLY_SUFFIXES)


class TrainGtGate:
    """Which cameras get their training-only depth/sem written this tick.

    Colour frames are never thinned here; only the GT planes are. On time
    (the smoothed tick interval within ``behind_ratio`` of the plan period)
    every due camera keeps its GT. Behind it, each camera keeps every other
    one of its own GT frames (``stride`` 2), so a 1 Hz camera is not starved
    by a 10 Hz one. Back under ``recover_ratio`` the full rate returns.

    ``thin=False`` keeps every due GT frame whatever the tick rate (clip mode:
    a clip that runs at a steady 4-5 Hz would otherwise thin for its whole
    length, IQU45 smoke at d3cfb7d). The EMA is still tracked.
    """

    def __init__(
        self,
        period_s: float = 1.0 / COLLECT_HZ,
        *,
        behind_ratio: float = 1.2,
        recover_ratio: float = 1.05,
        alpha: float = 0.2,
        thin: bool = True,
    ) -> None:
        self.period_s = float(period_s)
        self.thin = bool(thin)
        self.behind_ratio = float(behind_ratio)
        self.recover_ratio = float(recover_ratio)
        self.alpha = float(alpha)
        self.ema_s: float | None = None
        self.stride = 1
        self._seen: dict[str, int] = {}

    def reset(self) -> None:
        """Forget the tick history (respawn, level load, camera warm-up).

        The interval across a load or teleport is not loop lag. Without a
        reset that one long ``dt`` lifts the EMA over ``behind_ratio`` and GT
        drops to every other frame for seconds after every spawn.
        """
        self.ema_s = None
        self.stride = 1
        self._seen.clear()

    def select(self, dt_s: float | None, bases: Any) -> set[str]:
        if dt_s is not None and float(dt_s) > 0.0:
            dt = float(dt_s)
            self.ema_s = dt if self.ema_s is None else self.ema_s + self.alpha * (dt - self.ema_s)
        if self.ema_s is not None and self.thin:
            if self.stride == 1 and self.ema_s > self.period_s * self.behind_ratio:
                self.stride = 2
            elif self.stride == 2 and self.ema_s < self.period_s * self.recover_ratio:
                self.stride = 1
        keep: set[str] = set()
        for base in bases:
            cid = str(base)
            n = self._seen.get(cid, 0)
            self._seen[cid] = n + 1
            if self.stride == 1 or n % self.stride == 0:
                keep.add(cid)
        return keep


def _gt_png_bytes(arr: np.ndarray) -> bytes | None:
    """Lossless PNG for a 2-D uint8 (class id) or uint16 (depth cm) array."""
    if arr.ndim != 2 or arr.dtype not in (np.uint8, np.uint16):
        return None
    import cv2

    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    return buf.tobytes() if ok else None


def _plane(value: Any, dtype: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        arr = value
    else:
        try:
            arr = np.asarray(value)
        except Exception:
            return None
        if arr.dtype == object or arr.ndim == 0:
            try:
                arr = np.frombuffer(bytes(value), dtype=dtype)
            except Exception:
                return None
    if arr.dtype != np.dtype(dtype) and arr.ndim == 1 and arr.dtype == np.uint8 and dtype != np.uint8:
        arr = arr.view(dtype)
    n = int(np.prod(shape))
    flat = arr.reshape(-1)
    if flat.size < n:
        return None
    return flat[:n].reshape(shape)


def sem_class_ids(palette: Mapping[str, Any] | None) -> dict[str, int]:
    """Class id per annotation name: sorted names from 1, 0 is unknown."""
    return {name: i + 1 for i, name in enumerate(sorted(str(k) for k in dict(palette or {})))}


def _palette_keys(palette: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """Immutable snapshot of palette contents: ``(packed r<<16|g<<8|b, cid)``.

    Rebuilt from the current RGB ints and class ids on every call, in
    class-id order. In-place mutation of palette lists or ndarrays changes
    this tuple, so it is a safe ``lru_cache`` key (the cache never hashes
    the palette object or any other mutable). Raises on a malformed entry
    exactly where the per-class loop did.
    """
    out = []
    for name, cid in sem_class_ids(palette).items():
        r, g, b = (int(v) for v in list(palette[name])[:3])
        out.append(((r << 16) | (g << 8) | b, min(cid, 255)))
    return tuple(out)


@functools.lru_cache(maxsize=2)
def _sem_lut(keys: tuple[tuple[int, int], ...]) -> np.ndarray:
    """uint8 class id for every 24-bit colour, indexed by ``r | g<<8 | b<<16``.

    That index is the little-endian uint32 of an RGBA pixel with alpha masked
    off. Later entries overwrite earlier ones (the loop's last-wins). A packed
    key outside 0..2**24-1 can never equal a uint8 pixel's key and is skipped.
    16 MiB per palette; one palette per session, cache of 2.

    ``functools.lru_cache`` only inserts after this function returns, so a
    reader never sees a half-built LUT (two threads may each build a
    complete copy; one is stored). The array is then ``setflags(write=False)``
    so no caller can mutate a cached LUT. The LUT is not written after insert.
    """
    lut = np.zeros(1 << 24, dtype=np.uint8)
    for key, cid in keys:
        if 0 <= key < (1 << 24):
            lut[((key >> 16) & 0xFF) | (key & 0xFF00) | ((key & 0xFF) << 16)] = cid
    lut.setflags(write=False)
    return lut


def _sem_ids(arr: np.ndarray, palette: Mapping[str, Any]) -> np.ndarray:
    """Class id per pixel: one LUT gather instead of one full-frame pass per class."""
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] < 3:
        # Not a uint8 colour buffer: the original per-class compare, unchanged.
        rgb = arr[..., :3].astype(np.int32)
        key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        sem = np.zeros(key.shape, dtype=np.uint8)
        for k, cid in _palette_keys(palette):
            sem[key == k] = cid
        return sem
    keys = _palette_keys(palette)
    if arr.shape[-1] == 4 and arr.flags.c_contiguous:
        idx = arr.view("<u4")[..., 0] & np.uint32(0xFFFFFF)
    else:
        idx = arr[..., 0].astype(np.uint32)
        idx |= arr[..., 1].astype(np.uint32) << np.uint32(8)
        idx |= arr[..., 2].astype(np.uint32) << np.uint32(16)
    return np.take(_sem_lut(keys), idx)


def train_gt_from_raw(cam_id: str, cam: Any, raw: Any) -> dict[str, np.ndarray]:
    """``<cam>_depth`` uint16 cm and ``<cam>_sem`` uint8 class id from one reading.

    Depth is BeamNG's float32 buffer in [0, 1], scaled by the camera far
    plane (assumed linear; unverified until the live spot-check) and
    clamped at 65535 cm (655.35 m). NaN, +/-inf and negative samples are not
    measurements: they are written as 0 (invalid / unknown), never as the
    clamp, which readers take as the far plane (sky, free space). A far plane
    past 655.35 m (narrow is 800 m) saturates at 65535 and still means far.
    Annotation RGB is looked up in the palette from ``get_annotations()``; an
    unknown colour is class 0.
    """
    if not isinstance(raw, Mapping):
        return {}
    res = getattr(cam, "resolution", None)
    try:
        w, h = int(res[0]), int(res[1])
    except Exception:
        return {}
    out: dict[str, np.ndarray] = {}
    if getattr(cam, "is_render_depth", False):
        depth = _plane(raw.get("depth"), np.float32, (h, w))
        if depth is not None:
            far = float((getattr(cam, "near_far_planes", None) or (0.0, 0.0))[1])
            # One float64 working copy. NaN, +/-inf and negative samples are not
            # measurements: NaN/+/-inf in the *input* become 0 (unknown), never
            # the 65535 clamp that readers take as the far plane (same encoding
            # as depth-sentinel 91cc1fd); negatives clip to 0 below.
            bad = np.isfinite(depth)
            np.logical_not(bad, out=bad)
            with np.errstate(invalid="ignore", over="ignore"):
                cm = depth.astype(np.float64, copy=True)
                cm *= far
                cm *= 100.0
            np.putmask(cm, bad, 0.0)
            np.rint(cm, out=cm)
            np.clip(cm, 0, DEPTH_CM_MAX, out=cm)
            out[f"{cam_id}_depth"] = cm.astype(np.uint16)
    if getattr(cam, "is_render_annotations", False):
        ann = raw.get("annotation")
        arr = None
        if isinstance(ann, np.ndarray) and ann.ndim == 3:
            arr = ann
        elif ann is not None:
            arr = _plane(ann, np.uint8, (h, w, 4))
        if arr is not None:
            palette = dict(getattr(cam, "gvd_sem_palette", None) or {})
            out[f"{cam_id}_sem"] = _sem_ids(arr, palette)
    return out


def write_sem_classes(root: Path | str, palette: Mapping[str, Any] | None) -> Path:
    """``sem_classes.json``: id -> annotation name and its colour."""
    ids = sem_class_ids(palette)
    pal = dict(palette or {})
    payload = {
        "kind": "gvd_sem_classes",
        "train_only": True,
        "classes": {"0": "unknown", **{str(i): n for n, i in ids.items()}},
        "colours": {n: [int(v) for v in list(pal[n])[:3]] for n in ids},
    }
    path = Path(root) / "sem_classes.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _stamp_of(raw: Any) -> tuple[float | None, Any]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw), None
    if isinstance(raw, dict):
        wall = raw.get("wall", raw.get("t"))
        try:
            wall_f = None if wall is None else float(wall)
        except (TypeError, ValueError):
            wall_f = None
        return wall_f, raw.get("sensor_t")
    return None, None


def _window_of(raw: Any) -> tuple[float | None, float | None]:
    """Monotonic seconds right before and after the camera's BeamNG call."""
    if not isinstance(raw, dict):
        return None, None
    out = []
    for key in ("mono_before", "mono_after"):
        try:
            out.append(None if raw.get(key) is None else round(float(raw[key]), 6))
        except (TypeError, ValueError):
            out.append(None)
    return out[0], out[1]


def _capture_of(raw: Any) -> dict[str, Any]:
    """Capture bracket fields (python/data/capture_stamp.py) as the recorder sent them; none for old writers."""
    if not isinstance(raw, dict) or "cap_hi" not in raw:
        return {}
    from python.data.capture_stamp import STAMP_KEYS

    return {key: raw.get(key) for key in STAMP_KEYS}


def _call_s_of(raw: Any) -> float | None:
    """perf_counter duration of the camera's BeamNG call, or None (absent in old recordings)."""
    if not isinstance(raw, dict) or raw.get("call_s") is None:
        return None
    try:
        return round(float(raw["call_s"]), 6)
    except (TypeError, ValueError):
        return None


class RawFrameWriter:
    """One directory of per-camera PNG or ``.npy`` files plus two JSONL logs.

    ``state.jsonl`` is time, dt, and the camera pose that was current.
    ``gt.jsonl`` is the lane target. Pixels are not in either file.
    """

    def __init__(
        self,
        root: Path | str,
        cameras: list[dict[str, Any]] | None = None,
        *,
        per_dir: int | None = None,
    ) -> None:
        self.root = Path(root)
        if per_dir is not None and int(per_dir) < 1:
            raise ValueError("per_dir must be at least 1")
        # The folder size goes into raw_layout.json before any frame exists,
        # so a reader never meets a subfolder without it. A recording that
        # already has a size keeps it; one with unsized subfolders is refused.
        stored = check_raw_layout(self.root)
        if stored is not None and per_dir is not None and int(per_dir) != stored:
            raise ValueError(
                f"recording {self.root} stores raw_frames_per_dir={stored}; refusing per_dir={per_dir}"
            )
        self.per_dir = stored if stored is not None else int(per_dir or RAW_FRAMES_PER_DIR)
        self.raw = self.root / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        if stored is None:
            write_raw_layout(self.root, self.per_dir)
        self.state_path = self.root / "state.jsonl"
        self.gt_path = self.root / "gt.jsonl"
        self._state_log = _JsonlAppender(self.state_path)
        self._gt_log = _JsonlAppender(self.gt_path)
        self.cameras = list(cameras or [])
        self._by_id = {str(cam["id"]): cam for cam in self.cameras if cam.get("id")}
        self._prev_t: float | None = None
        self._prev_cam_t: dict[str, float] = {}
        self.stored_bytes = 0
        self._n = _next_index(_used_indices(self.root))
        self._write_cameras()

    def _write_cameras(self) -> None:
        payload = {
            "kind": "gvd_raw_cameras",
            "edited": False,
            "pixels": "png when the array is uint8, otherwise npy",
            "note": (
                "Each file is the array BeamNG returned. "
                "Resize, stitch, and the ego-edge mask run in the trainer loader."
            ),
            "cameras": self.cameras,
            "depth_kind": DEPTH_KIND,
            "depth_note": DEPTH_NOTE,
            "hz": dict(CAMERA_HZ),
            "png_ratio_measured": {
                "mean": PNG_RATIO_MEAN,
                "max": PNG_RATIO_MAX,
                "frames": 85,
                "source": "tests/fixtures/gt_run*.jpg",
            },
        }
        path = self.root / "cameras.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def write(
        self,
        frames: Mapping[str, Any] | None,
        *,
        t: float,
        timestamps: Mapping[str, Any] | None = None,
        ego: Mapping[str, Any] | None = None,
        wheel: Mapping[str, Any] | None = None,
        pedals: Mapping[str, Any] | None = None,
        tech: Mapping[str, Any] | None = None,
        driver: str | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.write_encoded(
            encode_cameras(frames),
            t=t,
            timestamps=timestamps,
            ego=ego,
            wheel=wheel,
            pedals=pedals,
            tech=tech,
            driver=driver,
            tags=tags,
        )

    def write_encoded(
        self,
        encoded: list[tuple[str, bytes, str, tuple[int, ...], str]],
        *,
        t: float,
        timestamps: Mapping[str, Any] | None = None,
        ego: Mapping[str, Any] | None = None,
        wheel: Mapping[str, Any] | None = None,
        pedals: Mapping[str, Any] | None = None,
        tech: Mapping[str, Any] | None = None,
        driver: str | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Write already-encoded camera bytes and one state line.

        Callers that encode on several threads still commit here one tick
        at a time, in capture order, so ``dt_s`` stays the capture gap.
        An empty payload adds no row and returns None, so a failed encode
        cannot open a hollow gt index with no PNG files.
        """
        if not encoded:
            return None
        idx = self._n
        t_store = round(float(t), 6)
        dt_s = None if self._prev_t is None else round(t_store - self._prev_t, 6)
        cams: dict[str, Any] = {}
        for cam_id, payload, suffix, shape, dtype in encoded:
            folder = self.raw / str(cam_id) / raw_subdir_name(idx, self.per_dir)
            final = folder / f"{idx:06d}{suffix}"
            _write_bytes(final, payload)
            self.stored_bytes += len(payload)
            stamp = None if timestamps is None else timestamps.get(cam_id)
            wall, sensor_t = _stamp_of(stamp)
            mono_before, mono_after = _window_of(stamp)
            cam_dt = None
            prev = self._prev_cam_t.get(str(cam_id))
            if wall is not None and prev is not None:
                cam_dt = round(float(wall) - prev, 6)
            if wall is not None:
                self._prev_cam_t[str(cam_id)] = float(wall)
            pose = dict(self._by_id.get(str(cam_id)) or self._by_id.get(train_only_base(cam_id)) or {})
            intr = pose.get("intrinsics") or {}
            cams[str(cam_id)] = {
                "file": str(final.relative_to(self.root)).replace("\\", "/"),
                "t": wall,
                "sensor_t": sensor_t,
                "mono_before": mono_before,
                "mono_after": mono_after,
                "call_s": _call_s_of(stamp),
                **_capture_of(stamp),
                "dt_s": cam_dt,
                "shape": [int(v) for v in shape],
                "dtype": str(dtype),
                "pos_m": pose.get("pos_m"),
                "yaw_deg": pose.get("yaw_deg"),
                "pitch_deg": pose.get("pitch_deg"),
                "fov_v": pose.get("fov_v"),
                "near_m": pose.get("near_m"),
                "far_m": pose.get("far_m"),
                "resolution": pose.get("resolution"),
                "K": [intr["fx"], intr["fy"], intr["cx"], intr["cy"]] if intr else None,
            }
            if is_train_only_cam(cam_id):
                cams[str(cam_id)]["train_only"] = True
        ego_d = {str(k): _jsonable(v) for k, v in dict(ego or {}).items()}
        wheel_d = {str(k): _jsonable(v) for k, v in dict(wheel or {}).items()}
        pedals_d = {str(k): _jsonable(v) for k, v in dict(pedals or {}).items()}
        who = str(driver or "")
        if who and who not in DRIVERS:
            who = "unknown"
        line = {
            "i": idx,
            "t": t_store,
            "dt_s": dt_s,
            "driver": who or None,
            "ego": ego_d,
            "wheel": wheel_d,
            "pedals": pedals_d,
            "capture": {
                "t": t_store,
                "dt_s": dt_s,
                "steer": wheel_d.get("steer", wheel_d.get("steering_input")),
                "throttle": pedals_d.get("throttle"),
                "brake": pedals_d.get("brake"),
                "speed_mps": ego_d.get("speed_mps"),
                "yaw_rate": ego_d.get("yaw_rate"),
                "pos": ego_d.get("pos"),
                "dir": ego_d.get("dir"),
                "driver": who or None,
                "gt": "gt.jsonl",
            },
            "cams": cams,
            "cam_span_ms": _rgb_span_ms(cams),
        }
        for key, value in dict(tags or {}).items():
            line[str(key)] = _jsonable(value)
        self._state_log.append(line)
        if tech is not None:
            self._gt_log.append({"i": idx, "t": t_store, "tech": _jsonable(dict(tech))})
        self._n = idx + 1
        self._prev_t = t_store
        return line


    def close(self) -> None:
        self._state_log.close()
        self._gt_log.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _rgb_span_ms(cams: Mapping[str, Any]) -> float | None:
    """Host-wall spread of the colour cameras read this tick (max - min), ms.

    The cameras are read one after another, so this is the skew a fusion
    step has to warp out. None with fewer than two stamped colour cameras.
    """
    walls = [
        float(entry["t"])
        for cid, entry in cams.items()
        if not is_train_only_cam(cid) and isinstance(entry, dict) and entry.get("t") is not None
    ]
    if len(walls) < 2:
        return None
    return round((max(walls) - min(walls)) * 1000.0, 3)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def read_image_file(path: Path | str) -> np.ndarray | None:
    """Decode a PNG (or other OpenCV image) without ``imread``.

    ``cv2.imread`` returns None for some Windows paths even when the file
    is a normal PNG. Reading the bytes and decoding them is the same
    pixels, and it is what the validator and the trainer both use.
    """
    return _decode_image_file(Path(path))


def repaired_copies(path: Path) -> list[Path]:
    """Repaired siblings of one capture. The original path is not included."""
    file = Path(path)
    found: list[Path] = []
    alongside = file.with_name(file.stem + ".repaired.png")
    if alongside != file:
        found.append(alongside)
    if file.parent.parent.name == "raw":
        root = file.parent.parent.parent
        found.append(root / "raw_repaired" / file.parent.name / file.name)
    elif is_raw_frame_path(file):
        shard = file.parent
        root = shard.parent.parent.parent
        found.append(root / "raw_repaired" / shard.parent.name / shard.name / file.name)
    return found


def png_signature_ok(path: Path | str) -> bool:
    """True when the file starts with the real PNG signature, not a CRLF rewrite."""
    try:
        with Path(path).open("rb") as handle:
            return handle.read(8) == PNG_SIG
    except OSError:
        return False


def image_file_decodable(path: Path | str) -> bool:
    """True when this path, or its repaired PNG sibling, can be opened as an image.

    A PNG is accepted on its signature. Full decode stays in the loader.
    ``raw`` and ``raw_repaired`` are not both required.
    """
    file = Path(path)
    if file.suffix.lower() == ".npy" and file.is_file():
        return True
    if file.suffix.lower() == ".png":
        if file.is_file() and png_signature_ok(file):
            return True
        for alt in repaired_copies(file):
            if alt.is_file() and png_signature_ok(alt):
                return True
    return False


def training_image_path(path: Path | str) -> Path | None:
    """The one file the loader will read for this capture, or None."""
    file = Path(path)
    if file.suffix.lower() == ".npy":
        return file if file.is_file() else None
    if file.suffix.lower() != ".png":
        return None
    if file.is_file() and png_signature_ok(file):
        return file
    for alt in repaired_copies(file):
        if alt.is_file() and png_signature_ok(alt):
            return alt
    return None


def cameras_for_row(row: Mapping[str, Any] | None) -> list[str]:
    """Strip cameras this tick recorded. The net paints any missing sector black."""
    cams = None if row is None else row.get("cams")
    if isinstance(cams, dict) and cams:
        names = [str(key) for key in cams if str(key) in STRIP_ORDER]
        if names:
            return names
    return list(STRIP_ORDER)


def row_has_decodable_frame(
    root: Path | str,
    row: Mapping[str, Any],
    cams: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """True when the strip has a decodable file the net can train on.

    ``cams`` is the trained camera list. With it, at least one of those
    cameras must decode, and ``main`` must decode whenever it is listed: a
    tick without the front picture would be stitched with a black main
    sector and still carry a real lane label. ``None`` keeps the old rule
    (any camera the strip uses).
    """
    try:
        index = int(row.get("i"))
    except (TypeError, ValueError):
        return False
    raw = Path(root) / "raw"
    row_cams = row.get("cams") if isinstance(row.get("cams"), dict) else {}

    def _decodes(cam: str) -> bool:
        meta = row_cams.get(cam) if isinstance(row_cams.get(cam), dict) else {}
        rel = str(meta.get("file") or "")
        if rel and image_file_decodable(Path(root) / rel):
            return True
        for suffix in (".png", ".npy"):
            for path in raw_frame_candidates(raw, cam, index, suffix):
                if image_file_decodable(path):
                    return True
        return False

    if cams:
        wanted = [str(cam) for cam in cams]
        if "main" in wanted and not _decodes("main"):
            return False
        return any(_decodes(cam) for cam in wanted)
    for cam in cameras_for_row(row):
        if _decodes(cam):
            return True
    return False


def training_frame_bytes(
    root: Path | str,
    *,
    progress: Any = None,
) -> tuple[int, int]:
    """Bytes and frame count the trainer reads. Each capture is counted once.

    A repaired PNG replaces the original in the total. The two copies are
    not added together. State and camera sidecars are included once.
    """
    root = Path(root)
    if not root.exists():
        return 0, 0
    check_raw_layout(root)
    total = 0
    frames = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if "raw_repaired" in path.parts:
            continue
        if is_raw_frame_path(path) and path.suffix.lower() in {".png", ".npy"}:
            if is_train_only_cam(raw_camera_of(path) or ""):
                continue  # depth / semantic GT: the trainer never reads it
            chosen = training_image_path(path)
            if chosen is None:
                continue
            try:
                total += int(chosen.stat().st_size)
            except OSError:
                continue
            frames += 1
            if progress is not None and frames % 5000 == 0:
                progress(frames, total)
            continue
        try:
            total += int(path.stat().st_size)
        except OSError:
            continue
    if progress is not None:
        progress(frames, total)
    return total, frames


def read_image_with_repair(path: Path | str) -> np.ndarray | None:
    """Decode ``path``, then a repaired copy if the original does not decode.

    The original file is only read. Nothing here deletes or rewrites it.
    """
    file = Path(path)
    image = _decode_image_file(file)
    if image is not None:
        return image
    for alt in repaired_copies(file):
        if alt.is_file():
            image = _decode_image_file(alt)
            if image is not None:
                return image
    return None


def _decode_image_file(file: Path) -> np.ndarray | None:
    import cv2

    try:
        data = np.fromfile(file, dtype=np.uint8)
    except OSError:
        return None
    if int(data.size) == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    return image


def load_raw_cameras(root: Path | str, index: int) -> dict[str, np.ndarray]:
    """Read this tick's camera files. No resize and no channel drop.

    A text-mode PNG that does not decode is replaced, for this read only, by
    ``raw_repaired/<cam>/NNNNNN.png`` when that copy exists.
    """
    root = Path(root)
    raw = root / "raw"
    frames: dict[str, np.ndarray] = {}
    if not raw.is_dir():
        return frames
    for folder in raw.iterdir():
        if not folder.is_dir():
            continue
        image = load_raw_camera(root, folder.name, index)
        if image is not None:
            frames[folder.name] = image
    return frames


def load_raw_camera(root: Path | str, cam: str, index: int) -> np.ndarray | None:
    """One camera's file for tick ``index``, read as ``load_raw_cameras`` reads it.

    The PNG wins when it exists (a repaired copy replaces one that does not
    decode); the ``.npy`` is read only when there is no PNG. None when neither
    gives a picture.
    """
    raw = Path(root) / "raw"
    png = _first_file(raw_frame_candidates(raw, str(cam), int(index), ".png"))
    if png is not None:
        return read_image_with_repair(png)
    npy = _first_file(raw_frame_candidates(raw, str(cam), int(index), ".npy"))
    if npy is not None:
        return np.load(npy)
    return None


def held_frames(
    root: Path | str,
    sources: Mapping[str, tuple[int | None, float]],
    reader: Any = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pictures and the 8 ages for one row's hold plan (``cam_hold.hold_sources``).

    Each camera's picture is its source row's file (``reader(cam, index)``,
    default ``load_raw_camera``). A source that does not decode is a black
    sector with age -1, so the age always says what the net sees.
    """
    from python.data.cam_hold import CAM_AGE_ORDER, NO_FRAME_AGE, ages_vector

    read = reader or (lambda cam, index: load_raw_camera(root, cam, index))
    frames: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    for cam in CAM_AGE_ORDER:
        src, age = sources.get(cam, (None, NO_FRAME_AGE))
        image = None if src is None else read(cam, int(src))
        if image is None:
            ages[cam] = NO_FRAME_AGE
            continue
        frames[cam] = image
        ages[cam] = float(age)
    return frames, ages_vector(ages)


def load_held_bgr(
    root: Path | str,
    sources: Mapping[str, tuple[int | None, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Hold-last training canvas from raw files and its 8 ages (``--cam-age``).

    Stitched by ``compose_strip``, the same call the live strip makes.
    """
    frames, ages = held_frames(root, sources)
    if not frames:
        raise FileNotFoundError(f"no decodable raw frame for this tick's hold plan under {Path(root) / 'raw'}")
    return compose_strip(frames), ages


def _first_file(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


class LossyFramesError(RuntimeError):
    """The folder has no ``raw/`` tree, only lossy ``strips/*.jpg``."""


def lossy_only(root: Path | str) -> bool:
    """True when ``root`` has ``strips/`` but no ``raw/``: frames would be JPEG."""
    root = Path(root)
    return not (root / "raw").is_dir() and (root / "strips").is_dir()


def refuse_lossy(root: Path | str, *, what: str = "training") -> None:
    """Raise ``LossyFramesError`` when ``root`` only has lossy JPEG strips."""
    if lossy_only(root):
        raise LossyFramesError(
            f"{root} has no raw/ folder, only lossy strips/*.jpg. {what} reads lossless "
            f"raw/<cam>/NNNNNN.png (or .npy) frames and refuses JPEG. "
            f"Only eval_scene_lanes --allow-lossy-eval reads the JPEG strips, for an eval."
        )


def load_training_bgr(root: Path | str, index: int, *, allow_lossy: bool = False) -> np.ndarray:
    """Stitch and resize at load time. The files on disk stay as saved.

    A recording that has ``raw/`` never falls through to ``strips/*.jpg``.
    A folder with only legacy ``strips/*.jpg`` raises ``LossyFramesError``
    unless ``allow_lossy`` (eval_scene_lanes ``--allow-lossy-eval``, or the
    dataset checker) asks for the JPEG.
    """
    root = Path(root)
    raw = root / "raw"
    if raw.is_dir():
        frames = load_raw_cameras(root, index)
        if not frames:
            raise FileNotFoundError(
                f"no decodable raw frame for index {int(index):06d} under {raw}"
            )
        return compose_strip(frames)
    strips = root / "strips"
    if not strips.is_dir():
        raise FileNotFoundError(f"no raw frames and no strips under {root}")
    if not allow_lossy:
        refuse_lossy(root)
    import cv2

    from python.data.strip_writer import CANVAS_H, CANVAS_W

    path = strips / f"{int(index):06d}.jpg"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if int(bgr.shape[0]) != CANVAS_H or int(bgr.shape[1]) != CANVAS_W:
        raise ValueError(f"{path} is {bgr.shape[1]}x{bgr.shape[0]}, expected {CANVAS_W}x{CANVAS_H}")
    return bgr


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _pick(sources: tuple[Mapping[str, Any], ...], keys: tuple[str, ...]) -> float | None:
    for src in sources:
        for key in keys:
            if key in src and src.get(key) is not None:
                got = _finite(src.get(key))
                if got is not None:
                    return got
    return None


def _vec3(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    out = []
    for item in value[:3]:
        got = _finite(item)
        if got is None:
            return None
        out.append(got)
    return out


def controls_from_state(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """Steer, pedals, speed, yaw, and pose from a BeamNG vehicle state.

    Missing fields stay None. This does not invent a driver.
    """
    state = dict(state or {})
    electrics = state.get("electrics") if isinstance(state.get("electrics"), dict) else {}
    sources = (electrics, state)
    pos = _vec3(state.get("pos"))
    direction = _vec3(state.get("dir") or state.get("forward"))
    vel = _vec3(state.get("vel") or state.get("velocity"))
    speed = _pick(sources, ("wheelspeed", "airspeed", "speed_mps"))
    if speed is None and vel is not None:
        speed = (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) ** 0.5
    return {
        "steer": _pick(sources, ("steering_input", "steering", "steer")),
        "throttle": _pick(sources, ("throttle_input", "throttle")),
        "brake": _pick(sources, ("brake_input", "brake")),
        "speed_mps": speed,
        "yaw_rate": _pick(sources, ("yaw_rate", "yawRate")),
        "pos": pos,
        "dir": direction,
        "damage": _pick(sources, ("damage",)),
    }


def yaw_rate_from_dirs(prev: Any, curr: Any, dt_s: float) -> float | None:
    """Yaw rate about Z from two forward vectors. Radians per second, CCW positive."""
    import math

    a = _vec3(prev)
    b = _vec3(curr)
    dt = _finite(dt_s)
    if a is None or b is None or dt is None or dt <= 0.0:
        return None

    def norm(v: list[float]) -> tuple[float, float]:
        length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if length < 1e-9:
            return 0.0, 0.0
        return v[0] / length, v[1] / length

    ax, ay = norm(a)
    bx, by = norm(b)
    dot = max(-1.0, min(1.0, ax * bx + ay * by))
    return math.atan2(ax * by - ay * bx, dot) / dt


def list_raw_images(root: Path | str) -> list[Path]:
    raw = Path(root) / "raw"
    if not raw.is_dir():
        return []
    check_raw_layout(root)
    found = []
    for path in raw.rglob("*"):
        if path.is_file() and path.suffix in {".png", ".npy"} and path.stem.isdigit():
            cam = raw_camera_of(path)
            if cam is not None and not is_train_only_cam(cam):
                found.append(path)
    return sorted(found, key=lambda path: (raw_camera_of(path), int(path.stem), str(path)))


def raw_image_counts(paths: list[Path]) -> dict[str, Any]:
    """Tick count is one camera, not the sum of every camera file.

    ``raw_frames`` is the main-camera count when that camera was recorded,
    otherwise the smallest camera count. ``raw_files`` is the sum.
    """
    per_cam: dict[str, int] = {}
    for path in paths:
        cam = raw_camera_of(path) or path.parent.name
        per_cam[cam] = per_cam.get(cam, 0) + 1
    if "main" in per_cam:
        ticks = int(per_cam["main"])
    elif per_cam:
        ticks = int(min(per_cam.values()))
    else:
        ticks = 0
    return {"raw_frames": ticks, "raw_files": int(sum(per_cam.values())), "per_cam": per_cam}


def raw_count_issues(per_cam: Mapping[str, int], schedules: int = 1) -> list[str]:
    """Cameras that share a planned rate should have the same file count.

    Pillars and the rear camera are slower on purpose, so they are not
    compared with the 10 Hz cameras. Cameras of one rate on the same phase
    (``CAMERA_PHASE_S``) take the same ticks, so their counts match. Cameras
    of one rate on staggered phases can differ by one frame per capture
    schedule (``schedules``: the collector restarts the schedule at every
    segment): the recording can stop between the two phases.
    """
    groups: dict[float, list[str]] = {}
    for cam in per_cam:
        if cam not in CAMERA_HZ:
            continue
        groups.setdefault(float(CAMERA_HZ[cam]), []).append(str(cam))
    issues: list[str] = []
    for hz, cams in sorted(groups.items()):
        if len(cams) < 2:
            continue
        counts = {int(per_cam[cam]) for cam in cams}
        if len(counts) == 1:
            continue
        phases = {round(float(CAMERA_PHASE_S.get(cam, 0.0)) % (1.0 / hz), 9) for cam in cams}
        if len(phases) > 1 and max(counts) - min(counts) <= max(1, int(schedules)):
            continue
        detail = ", ".join(f"{cam}={int(per_cam[cam])}" for cam in sorted(cams))
        issues.append(f"raw count mismatch at {hz:.0f} Hz ({detail})")
    return issues
