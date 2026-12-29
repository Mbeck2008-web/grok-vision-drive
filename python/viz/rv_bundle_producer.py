#!/usr/bin/env python3
"""Opt-in offline producer for 15 s Reality View conditioning bundles.

Reads recorded RGB, planar depth, semantics and ego poses one camera frame at a
time and writes the existing rv_bundle_saver format. Recorded depth and semantics
are simulation labels: offline use only. BEV conditioning is never a driving input.

Conventions:
- Time is recorded simulation time, ego.sim_t, in seconds.
- Ego frame: +X right, +Y forward, +Z up, metres from the vehicle origin.
- Camera frame: +X right, +Y down, +Z forward (optical axis).
- Poses are T_world_from_ego.
- BEV grid is (T, C, Y, X); each slice is in the ego frame at that slice's time.
"""
from __future__ import annotations

import bisect
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from python.debug.vehicle_origin import ego_model_from_collect, ref_in_origin_frame_m
from python.viz.rv_bundle_saver import (
    CANONICAL_8_CAMS,
    DEFAULT_MAX_BUNDLE_BYTES,
    DEFAULT_MAX_POINTS,
    BevMemory15s,
    BundleError,
    CameraCalibration,
    ConditioningMaps,
    PointCloud3D,
    RvBundle,
    load_rv_bundle,
    save_rv_bundle,
)

ROOT = Path(__file__).resolve().parents[2]
PRODUCER_SCHEMA = "gvd.rv_bundle_producer.v1"
WINDOW_S = 15.0
MAX_GAP_S = 1.5
RIG = CANONICAL_8_CAMS
BEV_BOUNDS = (-32.0, 32.0, -64.0, 64.0)
BEV_RESOLUTION_M = 1.0
BEV_CHANNELS = ("static_occupancy", "static_height_m", "visible_objects", "hidden_objects")
DYNAMIC_CLASSES = frozenset({
    "CAR", "TRUCK", "TRUCK_TRAILERS", "BUS", "MOTORCYCLE", "BICYCLE", "BIKE",
    "PEDESTRIAN", "PERSON", "TRAILER", "MOTORBIKE",
})
EGO_LO = np.array([-1.15, -2.65, 0.12])
EGO_HI = np.array([1.15, 2.65, 2.00])
EPS = 1e-6
MAX_BEV_SLICES = 600
MAX_FILE_BYTES = 64 * 1024 * 1024


class ProducerError(BundleError):
    """The recording or bundle cannot produce a complete 15 s bundle."""


def peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v / (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else v / 1024.0


def _num(v: Any, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ProducerError(f"{name} must be a finite number")
    f = float(v)
    if not math.isfinite(f):
        raise ProducerError(f"{name} must be a finite number")
    return f


def _int(v: Any, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ProducerError(f"{name} must be an integer >= {lo}" + (f" and <= {hi}" if hi is not None else ""))
    return v


def _vec(v: Any, n: int, name: str) -> np.ndarray:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ProducerError(f"{name} must have {n} components")
    return np.array([_num(x, name) for x in v], dtype=np.float64)


def _unit(v: np.ndarray, name: str) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        raise ProducerError(f"{name} is degenerate")
    return v / n


def _reject_constant(s: str):
    raise ProducerError(f"non-finite JSON value {s}")


def _parse(text: str, where: str):
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ProducerError(f"corrupt JSON in {where}: {exc}") from exc


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise ProducerError(f"missing required file: {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ProducerError(f"file too large: {path}")
    return path.read_text(encoding="utf-8")


def _read_obj(path: Path) -> dict:
    d = _parse(_read_text(path), str(path))
    if not isinstance(d, dict):
        raise ProducerError(f"{path} must contain a JSON object")
    return d


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ego_pose(ego: Any, ref: np.ndarray, where: str) -> np.ndarray:
    if not isinstance(ego, dict):
        raise ProducerError(f"{where}: missing ego pose")
    pos = _vec(ego.get("pos"), 3, f"{where}.pos")
    fwd = _unit(_vec(ego.get("dir"), 3, f"{where}.dir"), f"{where}.dir")
    up = _vec(ego.get("up"), 3, f"{where}.up")
    right = _unit(np.cross(fwd, up), f"{where} orientation")
    up = np.cross(right, fwd)
    rot = np.stack([right, fwd, up], axis=1)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = pos - rot @ ref
    return pose


def _apply(tf: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64) @ tf[:3, :3].T + tf[:3, 3]


def _inverse(tf: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = tf[:3, :3].T
    out[:3, 3] = -tf[:3, :3].T @ tf[:3, 3]
    return out


def _safe_file(clip: Path, entry: Any, where: str) -> Path:
    rel = entry.get("file") if isinstance(entry, dict) else None
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ProducerError(f"{where}: missing or invalid file reference")
    norm = rel.replace("\\", "/")
    pp = PurePosixPath(norm)
    wp = PureWindowsPath(rel)
    if pp.is_absolute() or wp.is_absolute() or wp.drive or ".." in pp.parts:
        raise ProducerError(f"{where}: unsafe file reference {rel!r}")
    path = clip.joinpath(*pp.parts)
    if not path.is_file():
        raise ProducerError(f"{where}: missing file {rel}")
    return path


def _check_png(data: bytes, path: Path) -> None:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ProducerError(f"corrupt PNG signature: {path}")
    i = 8
    first = True
    while i + 12 <= len(data):
        n = int.from_bytes(data[i:i + 4], "big")
        end = i + 12 + n
        if end > len(data):
            raise ProducerError(f"corrupt or truncated PNG: {path}")
        kind = data[i + 4:i + 8]
        crc = int.from_bytes(data[i + 8 + n:end], "big")
        if zlib.crc32(data[i + 4:i + 8 + n]) & 0xFFFFFFFF != crc:
            raise ProducerError(f"corrupt PNG checksum: {path}")
        if first:
            if kind != b"IHDR" or n != 13:
                raise ProducerError(f"corrupt PNG header: {path}")
            w = int.from_bytes(data[i + 8:i + 12], "big")
            h = int.from_bytes(data[i + 12:i + 16], "big")
            if w <= 0 or h <= 0 or w * h > 16_000_000:
                raise ProducerError(f"invalid PNG dimensions: {path}")
            first = False
        if kind == b"IEND":
            return
        i = end
    raise ProducerError(f"corrupt or truncated PNG: {path}")


def _read_camera(clip: Path, entries: Mapping[str, Any], cam: "_Cam", row: int):
    """Decode and validate one camera observation. Returns RGB, depth metres, semantics."""
    import cv2

    raw = {}
    for suffix in ("", "_depth", "_sem"):
        key = cam.name + suffix
        path = _safe_file(clip, entries.get(key), f"frame {row} {key}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ProducerError(f"file too large: {path}")
        data = path.read_bytes()
        try:
            if path.suffix.lower() == ".npy":
                stream = io.BytesIO(data)
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ProducerError(f"unsupported NPY version: {path}")
                if dtype.hasobject or math.prod(shape) * dtype.itemsize > MAX_FILE_BYTES:
                    raise ProducerError(f"invalid NPY data: {path}")
                stream.seek(0)
                arr = np.load(stream, allow_pickle=False)
            else:
                _check_png(data, path)
                arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except ProducerError:
            raise
        except Exception as exc:
            raise ProducerError(f"corrupt image {path}: {exc}") from exc
        if arr is None or not isinstance(arr, np.ndarray):
            raise ProducerError(f"corrupt image: {path}")
        h, w = cam.cal.height, cam.cal.width
        if suffix == "":
            good = arr.shape == (h, w, 3) and arr.dtype == np.uint8
        elif suffix == "_depth":
            good = arr.shape == (h, w) and arr.dtype == np.uint16
        else:
            good = arr.shape == (h, w) and arr.dtype in (np.dtype("uint8"), np.dtype("uint16"))
        if not good:
            raise ProducerError(
                f"frame {row} {key}: incompatible image shape/dtype {arr.shape}/{arr.dtype} in {path}"
            )
        if suffix == "" and path.suffix.lower() != ".npy":
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        raw[suffix] = arr
    cm = raw["_depth"]
    sentinel = min(65535, int(round(cam.far_m * 100.0)))
    valid = (cm > 0) & (cm < sentinel)
    depth = np.where(valid, cm.astype(np.float32) / np.float32(100.0), np.float32(0.0)).astype(np.float32)
    return raw[""], depth, raw["_sem"].astype(np.int32, copy=False)


class _Cam:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.name = str(cfg["id"])
        res = cfg.get("resolution")
        if not isinstance(res, list) or len(res) != 2:
            raise ProducerError(f"camera {self.name}: invalid resolution")
        w = _int(res[0], f"camera {self.name} width", 1, 8192)
        h = _int(res[1], f"camera {self.name} height", 1, 8192)
        intr = cfg.get("intrinsics")
        if not isinstance(intr, dict) or intr.get("model", "pinhole") != "pinhole":
            raise ProducerError(f"camera {self.name}: only pinhole intrinsics are supported")
        fx, fy, cx, cy = [_num(intr.get(k), f"camera {self.name} {k}") for k in ("fx", "fy", "cx", "cy")]
        if fx <= 0 or fy <= 0:
            raise ProducerError(f"camera {self.name}: focal lengths must be positive")
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        if "K" in intr:
            kk = np.asarray(intr["K"], dtype=np.float64)
            if kk.shape != (3, 3) or not np.allclose(kk, k, rtol=1e-6, atol=1e-6):
                raise ProducerError(f"camera {self.name}: inconsistent or unsupported intrinsic matrix")
        dist = intr.get("distortion")
        if dist is not None:
            if not isinstance(dist, list) or any(_num(x, "distortion") != 0.0 for x in dist):
                raise ProducerError(f"camera {self.name}: distorted cameras are not supported")
        if cfg.get("depth_kind", "planar_z_cm") != "planar_z_cm":
            raise ProducerError(f"camera {self.name}: unsupported depth_kind {cfg.get('depth_kind')!r}")
        self.far_m = _num(cfg.get("far_m"), f"camera {self.name} far_m")
        if self.far_m <= 0:
            raise ProducerError(f"camera {self.name}: far_m must be positive")
        pos = _vec(cfg.get("pos_m"), 3, f"camera {self.name} pos_m")
        fwd = _unit(_vec(cfg.get("direction"), 3, f"camera {self.name} direction"), "camera direction")
        up = _vec(cfg.get("up"), 3, f"camera {self.name} up")
        right = _unit(np.cross(fwd, up), f"camera {self.name} orientation")
        up = np.cross(right, fwd)
        ext = np.eye(4, dtype=np.float64)
        ext[:3, 0] = right
        ext[:3, 1] = -up
        ext[:3, 2] = fwd
        ext[:3, 3] = pos
        fov = None if cfg.get("fov_v") is None else _num(cfg.get("fov_v"), f"camera {self.name} fov_v")
        self.cal = CameraCalibration(
            name=self.name, width=w, height=h, intrinsics=k, extrinsics=ext,
            distortion=(), fov_deg=fov, extrinsic_convention="T_ego_from_cam",
        )
        self.k = (fx, fy, cx, cy)
        self.ext = ext

    def check_frame(self, entry: Any, row: int) -> None:
        if not isinstance(entry, dict):
            raise ProducerError(f"frame {row} camera {self.name}: invalid entry")
        for key in ("pos_m", "direction", "up", "resolution", "far_m", "yaw_deg", "pitch_deg", "depth_kind"):
            if key not in entry or key not in self.cfg:
                continue
            a, b = entry[key], self.cfg[key]
            if key == "depth_kind":
                same = a == b
            else:
                aa = np.asarray(a, dtype=np.float64)
                bb = np.asarray(b, dtype=np.float64)
                same = aa.shape == bb.shape and bool(np.allclose(aa, bb, rtol=1e-6, atol=1e-6))
            if not same:
                raise ProducerError(f"frame {row} camera {self.name}: calibration {key} changed within the clip")
        if "K" in entry:
            k4 = np.asarray(entry["K"], dtype=np.float64)
            ok = False
            if k4.shape == (4,):
                ok = bool(np.allclose(k4, self.k, rtol=1e-6, atol=1e-6))
            elif k4.shape == (3, 3):
                ok = bool(np.allclose(k4, self.cal.intrinsics, rtol=1e-6, atol=1e-6))
            if not ok:
                raise ProducerError(f"frame {row} camera {self.name}: intrinsic calibration changed")

    def unproject(self, depth: np.ndarray, stride: int):
        ys = np.arange(0, self.cal.height, stride)
        xs = np.arange(0, self.cal.width, stride)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        z = depth[gy, gx].astype(np.float64)
        fx, fy, cx, cy = self.k
        cam = np.stack([(gx + 0.5 - cx) / fx * z, (gy + 0.5 - cy) / fy * z, z], axis=-1)
        ego = _apply(self.ext, cam.reshape(-1, 3))
        return gy, gx, ego


def _thin(n: int, cap: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    if cap == 1:
        return np.array([n - 1], dtype=np.int64)
    return np.linspace(0, n - 1, cap, dtype=np.int64)


class StaticWorldMemory:
    """World-anchored voxel memory retaining observations for a full 15 seconds.

    Newest observation of a voxel wins. An observation expires only when its age
    exceeds 15 s. If the point cap is exceeded, points are thinned uniformly over
    time so that the beginning of the window is not discarded.
    """

    def __init__(self, voxel_m: float = 0.25, max_points: int = 200_000):
        self.voxel_m = _num(voxel_m, "voxel_m")
        if self.voxel_m <= 0:
            raise ProducerError("voxel_m must be positive")
        self.max_points = _int(max_points, "max_points", 1, DEFAULT_MAX_POINTS)
        self._data = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.uint8),
            np.empty((0,), np.int32),
            np.empty((0,), np.float64),
        )
        self._pending: list = []
        self.thinning_events = 0
        self.last_t: float | None = None

    def _take(self, data, idx):
        return tuple(a[idx] for a in data)

    def _dedupe(self, data):
        p = data[0]
        if len(p) == 0:
            return data
        q = np.floor(p / self.voxel_m)
        if not np.all(np.isfinite(q)) or np.any(np.abs(q) >= (1 << 20)):
            raise ProducerError("point lies outside the supported memory range")
        qi = q.astype(np.int64) + (1 << 20)
        keys = (qi[:, 0] << 42) | (qi[:, 1] << 21) | qi[:, 2]
        # Input order is chronological; scan backwards to retain the newest point.
        _, rev = np.unique(keys[::-1], return_index=True)
        keep = np.sort(len(keys) - 1 - rev)
        return self._take(data, keep)

    def _flush(self):
        if not self._pending:
            return
        parts = [self._data] + self._pending
        data = tuple(np.concatenate([p[j] for p in parts], axis=0) for j in range(4))
        self._pending = []
        self._data = self._dedupe(data)
        if len(self._data[0]) > self.max_points + max(1, self.max_points // 4):
            self._data = self._take(self._data, _thin(len(self._data[0]), self.max_points))
            self.thinning_events += 1

    def add(self, xyz, rgb, semantics, t_s: float) -> None:
        t = _num(t_s, "memory timestamp")
        if self.last_t is not None and t < self.last_t:
            raise ProducerError("memory timestamps must be non-decreasing")
        p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        c = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
        s = np.asarray(semantics, dtype=np.int32).reshape(-1)
        if not (len(p) == len(c) == len(s)):
            raise ProducerError("memory point attributes disagree")
        if not np.all(np.isfinite(p)):
            raise ProducerError("memory contains non-finite points")
        self.last_t = t
        if len(p):
            chunk = self._dedupe((p.copy(), c.copy(), s.copy(), np.full(len(p), t, np.float64)))
            self._pending.append(chunk)
        self.expire(t)
        pending = sum(len(c[0]) for c in self._pending)
        # Amortize merging, while keeping temporary storage bounded.
        if pending and (pending >= max(4096, min(self.max_points // 4, 50_000)) or
                        len(self._data[0]) + pending > self.max_points + max(1, self.max_points // 4)):
            self._flush()

    def expire(self, t_s: float) -> None:
        t = _num(t_s, "memory timestamp")
        cutoff = t - WINDOW_S
        ages = self._data[3]
        pending_expired = any(bool(np.any(c[3] < cutoff - EPS)) for c in self._pending)
        if len(ages) and float(ages.min()) < cutoff - EPS:
            self._data = tuple(a[ages >= cutoff - EPS] for a in self._data)
        if pending_expired:
            self._pending = [
                tuple(a[c[3] >= cutoff - EPS] for a in c) for c in self._pending
            ]

    def filter(self, keep: np.ndarray) -> None:
        self._flush()
        self._data = self._take(self._data, keep)

    def arrays(self):
        self._flush()
        return self._data

    def __len__(self) -> int:
        return len(self._data[0]) + sum(len(c[0]) for c in self._pending)


def _load_rows(clip: Path):
    path = clip / "state.jsonl"
    if not path.is_file():
        raise ProducerError(f"missing required file: {path}")
    rows = []
    prev_t = None
    prev_i = None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for lineno, line in enumerate(fh, 1):
            h.update(line)
            if not line.strip():
                continue
            r = _parse(line.decode("utf-8"), f"state.jsonl line {lineno}")
            if not isinstance(r, dict):
                raise ProducerError(f"state.jsonl line {lineno}: expected an object")
            idx = _int(r.get("i"), f"state.jsonl line {lineno} i", 0)
            if prev_i is not None and idx != prev_i + 1:
                raise ProducerError(f"state.jsonl line {lineno}: non-contiguous frame index")
            ego = r.get("ego")
            if not isinstance(ego, dict) or "sim_t" not in ego:
                raise ProducerError(f"frame {idx}: missing ego.sim_t")
            t = _num(ego["sim_t"], f"frame {idx} ego.sim_t")
            if prev_t is not None and t <= prev_t:
                raise ProducerError(f"frame {idx}: timestamps must be strictly increasing")
            cams = r.get("cams")
            if not isinstance(cams, dict):
                raise ProducerError(f"frame {idx}: missing cams")
            rows.append({
                "i": idx, "t": t, "segment": r.get("segment"), "map": r.get("map"),
                "ego": {k: ego.get(k) for k in ("pos", "dir", "up")}, "cams": cams,
            })
            prev_t, prev_i = t, idx
    if not rows:
        raise ProducerError("state.jsonl contains no frames")
    return rows, h.hexdigest()


def _select_spot(rows, at_s, anchor: str) -> int:
    times = [r["t"] for r in rows]
    first = times[0]
    if times[-1] - first < WINDOW_S - EPS:
        raise ProducerError(
            f"clip is shorter than 15 s ({times[-1] - first:.3f} s); a complete 15 s window is required"
        )

    def candidate(j):
        c = rows[j]["cams"]
        return f"{anchor}_depth" in c or f"{anchor}_sem" in c

    if at_s is None:
        limit = len(rows) - 1
        indices = [j for j in range(len(rows)) if candidate(j)]
        if not indices:
            raise ProducerError(f"missing required depth and semantic streams for camera {anchor}")
        for j in indices:
            if times[j] - first >= WINDOW_S - EPS:
                return j
        raise ProducerError(f"missing a {anchor} depth frame with 15 s of history")
    offset = _num(at_s, "at_s")
    if offset < 0 or offset > times[-1] - first + EPS:
        raise ProducerError(f"at_s must be between 0 and {times[-1] - first:.3f} s")
    limit = bisect.bisect_right(times, first + offset + EPS) - 1
    if times[limit] - first < WINDOW_S - EPS:
        raise ProducerError("selected spot has less than 15 s of recorded history")
    for j in range(limit, -1, -1):
        if times[limit] - times[j] > MAX_GAP_S + EPS:
            break
        if candidate(j):
            if times[j] - first < WINDOW_S - EPS:
                break
            return j
    raise ProducerError(f"missing required depth and semantic streams for camera {anchor} near at_s={offset:.3f}")


def _check_gaps(times: Sequence[float], start: float, end: float, what: str) -> None:
    if not times:
        raise ProducerError(f"missing required {what} in the selected 15 s window")
    seq = [start] + list(times) + [end]
    for a, b in zip(seq, seq[1:]):
        if b - a > MAX_GAP_S + EPS:
            raise ProducerError(f"recording gap of {b - a:.3f} s in {what} (maximum {MAX_GAP_S:.1f} s)")


def adapt_bev_snapshots(snapshots: Iterable[Any]) -> list[dict]:
    """Normalize optional #456 BevMemorySnapshotV2 objects or serialized mappings.

    Snapshot positions are world coordinates and t_s is simulation time.
    The adapter does not import #456, which is not required on this branch.
    """
    out = []
    prev = None
    for s in snapshots:
        if isinstance(s, Mapping):
            d = s
        elif hasattr(s, "schema_version"):
            d = {k: getattr(s, k, None) for k in (
                "schema_version", "t_s", "horizon_s", "pos_xyz", "vel_xy", "size_lwh",
                "yaw_rad", "age_s", "visible", "confidence", "vis_state")}
        else:
            raise ProducerError("invalid BEV snapshot")
        try:
            ver = d.get("schema_version")
            if isinstance(ver, bool) or not isinstance(ver, (int, np.integer)) or int(ver) != 2:
                raise ProducerError("BEV snapshot schema_version must be 2")
            t = _num(d["t_s"], "BEV snapshot t_s")
            horizon = _num(d["horizon_s"], "BEV snapshot horizon_s")
            if horizon <= 0:
                raise ProducerError("BEV snapshot horizon_s must be positive")
            pos = np.asarray(d["pos_xyz"], dtype=np.float64)
            if pos.size == 0:
                pos = pos.reshape(0, 3)
            if pos.ndim != 2 or pos.shape[1] != 3:
                raise ProducerError("BEV snapshot pos_xyz must have shape (M, 3)")
            m = len(pos)
            if m > 1024:
                raise ProducerError("BEV snapshot has too many objects")

            def arr(name, shape):
                a = np.asarray(d[name], dtype=np.float64)
                if a.size == 0:
                    a = a.reshape(shape)
                if a.shape != shape or not np.all(np.isfinite(a)):
                    raise ProducerError(f"BEV snapshot {name} has invalid shape or values")
                return a

            if not np.all(np.isfinite(pos)):
                raise ProducerError("BEV snapshot pos_xyz contains non-finite values")
            vel = arr("vel_xy", (m, 2))
            size = arr("size_lwh", (m, 3))
            yaw = arr("yaw_rad", (m,))
            age = arr("age_s", (m,))
            conf = arr("confidence", (m,))
            vis = np.asarray(d["visible"])
            if vis.size == 0:
                vis = vis.reshape(0).astype(bool)
            if vis.shape != (m,) or vis.dtype.kind != "b":
                raise ProducerError("BEV snapshot visible must be a boolean array")
            state = arr("vis_state", (m,))
            if np.any(~np.isin(state, [0, 1, 2])):
                raise ProducerError("BEV snapshot vis_state is invalid")
            if np.any(size <= 0) or np.any(size > 100) or np.any(age < 0):
                raise ProducerError("BEV snapshot sizes or ages are invalid")
            if np.any((conf < 0) | (conf > 1)):
                raise ProducerError("BEV snapshot confidence must be in [0, 1]")
            if prev is not None and t <= prev:
                raise ProducerError("BEV snapshot timestamps must be strictly increasing")
            prev = t
            out.append({
                "t": t, "horizon": min(horizon, WINDOW_S), "pos": pos.copy(), "vel": vel,
                "size": size, "yaw": yaw, "age": age, "conf": conf,
                "visible": vis.astype(bool) & (state == 0),
            })
        except ProducerError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ProducerError(f"invalid BEV snapshot: {exc}") from exc
    return out


def _grid_cells(xy: np.ndarray):
    x0, x1, y0, y1 = BEV_BOUNDS
    nx = int(round((x1 - x0) / BEV_RESOLUTION_M))
    ny = int(round((y1 - y0) / BEV_RESOLUTION_M))
    if len(xy) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    fx = np.floor((xy[:, 0] - x0) / BEV_RESOLUTION_M)
    fy = np.floor((xy[:, 1] - y0) / BEV_RESOLUTION_M)
    ok = (fx >= 0) & (fx < nx) & (fy >= 0) & (fy < ny)
    idx = np.flatnonzero(ok)
    flat = fy[ok].astype(np.int64) * nx + fx[ok].astype(np.int64)
    return idx, flat


def _render_bev(static, hidden, visible, world_to_ego, t: float) -> np.ndarray:
    x0, x1, y0, y1 = BEV_BOUNDS
    nx = int(round((x1 - x0) / BEV_RESOLUTION_M))
    ny = int(round((y1 - y0) / BEV_RESOLUTION_M))
    g = np.zeros((len(BEV_CHANNELS), ny, nx), dtype=np.float32)
    if len(static[0]):
        p = _apply(world_to_ego, static[0])
        idx, flat = _grid_cells(p[:, :2])
        if len(idx):
            g[0].reshape(-1)[flat] = 1.0
            height = np.full(ny * nx, -np.inf, dtype=np.float32)
            np.maximum.at(height, flat, p[idx, 2].astype(np.float32))
            used = np.isfinite(height)
            g[1].reshape(-1)[used] = height[used]
    for channel, data in ((2, visible), (3, hidden)):
        if data is not None and len(data[0]):
            p = _apply(world_to_ego, data[0])
            idx, flat = _grid_cells(p[:, :2])
            conf = np.clip(1.0 - 0.85 * (t - data[3][idx]) / (WINDOW_S + EPS), 0.0, 1.0)
            np.maximum.at(g[channel].reshape(-1), flat, conf.astype(np.float32))
    return g


def _paint_snapshot(g, snap, t, world_pose):
    inv = _inverse(world_pose)
    x0, x1, y0, y1 = BEV_BOUNDS
    nx = int(round((x1 - x0) / BEV_RESOLUTION_M))
    ny = int(round((y1 - y0) / BEV_RESOLUTION_M))
    dt = t - snap["t"]
    for j in range(len(snap["pos"])):
        age = float(snap["age"][j] + dt)
        if age > snap["horizon"] + EPS:
            continue
        pos = snap["pos"][j].copy()
        visible = bool(snap["visible"][j]) and abs(dt) <= EPS
        if dt > EPS:
            pos[:2] += snap["vel"][j] * dt
        local = _apply(inv, pos[None, :])[0]
        length, width, _ = snap["size"][j]
        radius = 0.5 * math.hypot(float(length), float(width))
        ax = max(0, int(math.floor((local[0] - radius - x0) / BEV_RESOLUTION_M)))
        bx = min(nx - 1, int(math.floor((local[0] + radius - x0) / BEV_RESOLUTION_M)))
        ay = max(0, int(math.floor((local[1] - radius - y0) / BEV_RESOLUTION_M)))
        by = min(ny - 1, int(math.floor((local[1] + radius - y0) / BEV_RESOLUTION_M)))
        if ax > bx or ay > by:
            continue
        channel = 2 if visible else 3
        conf = float(snap["conf"][j])
        if dt > EPS:
            conf *= max(0.0, 1.0 - 0.85 * dt / WINDOW_S)
        yy, xx = np.mgrid[ay:by + 1, ax:bx + 1]
        px = x0 + (xx + 0.5) * BEV_RESOLUTION_M
        py = y0 + (yy + 0.5) * BEV_RESOLUTION_M
        pts = np.stack([px.ravel(), py.ravel(), np.full(px.size, local[2])], axis=1)
        world = _apply(world_pose, pts)
        dx = world[:, 0] - pos[0]
        dy = world[:, 1] - pos[1]
        c, s = math.cos(float(snap["yaw"][j])), math.sin(float(snap["yaw"][j]))
        inside = (np.abs(dx * c + dy * s) <= length / 2) & (np.abs(-dx * s + dy * c) <= width / 2)
        mask = inside.reshape(xx.shape)
        cy = int(math.floor((local[1] - y0) / BEV_RESOLUTION_M))
        cx = int(math.floor((local[0] - x0) / BEV_RESOLUTION_M))
        if ay <= cy <= by and ax <= cx <= bx:
            mask[cy - ay, cx - ax] = True
        view = g[channel, ay:by + 1, ax:bx + 1]
        view[mask] = np.maximum(view[mask], conf)


def _retain_hidden(points: np.ndarray, world_to_ego: np.ndarray, cam: _Cam,
                   depth: np.ndarray) -> np.ndarray:
    """Drop remembered dynamic points that this camera now sees moved or replaced."""
    keep = np.ones(len(points), dtype=bool)
    if len(points) == 0:
        return keep
    ego = _apply(world_to_ego, points)
    c = _apply(_inverse(cam.ext), ego)
    z = c[:, 2]
    front = z > 0.05
    fx, fy, cx, cy = cam.k
    idx = np.flatnonzero(front)
    u = np.floor(cx + fx * c[idx, 0] / z[idx])
    v = np.floor(cy + fy * c[idx, 1] / z[idx])
    inside = (u >= 0) & (u < cam.cal.width) & (v >= 0) & (v < cam.cal.height)
    idx, u, v = idx[inside], u[inside].astype(np.int64), v[inside].astype(np.int64)
    observed = depth[v, u]
    zz = z[idx]
    margin = np.maximum(0.3, 0.03 * zz)
    measured = observed > 0
    # Only a nearer measured surface indicates occlusion.
    keep[idx[measured & (observed >= zz - margin)]] = False
    return keep


def _join(parts):
    if not parts:
        return (
            np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8),
            np.empty((0,), np.int32), np.empty((0,), np.float64),
        )
    return tuple(np.concatenate([p[j] for p in parts], axis=0) for j in range(4))


def _build(clip: Path, at_s, cameras, stride, voxel_m, max_points, vehicle_jbeam, bev_snapshots):
    collect = _read_obj(clip / "collect.json")
    model = ego_model_from_collect(collect)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model):
        raise ProducerError(f"invalid ego model {model!r}")
    jbeam = Path(vehicle_jbeam) if vehicle_jbeam is not None else (
        ROOT / "tests" / "fixtures" / "vehicles" / f"{model}_refnodes.jbeam")
    if not jbeam.is_file():
        raise ProducerError(f"missing vehicle reference geometry for {model}: {jbeam}")
    ref, _ = ref_in_origin_frame_m(model, jbeam=jbeam)
    ref = np.asarray(ref, dtype=np.float64)

    cam_doc = _read_obj(clip / "cameras.json")
    if cam_doc.get("depth_kind", "planar_z_cm") != "planar_z_cm":
        raise ProducerError(f"unsupported depth_kind {cam_doc.get('depth_kind')!r}")
    entries = cam_doc.get("cameras")
    if not isinstance(entries, list):
        raise ProducerError("cameras.json: missing cameras list")
    cam_cfgs = {}
    for c in entries:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            raise ProducerError("cameras.json: invalid camera entry")
        if c["id"] in cam_cfgs:
            raise ProducerError(f"cameras.json: duplicate camera {c['id']}")
        cam_cfgs[c["id"]] = c

    classes_raw = _read_obj(clip / "sem_classes.json").get("classes")
    if not isinstance(classes_raw, dict) or not classes_raw:
        raise ProducerError("sem_classes.json: missing classes")
    classes = {}
    for k, v in classes_raw.items():
        if not isinstance(k, str) or not k.isdigit() or not isinstance(v, str):
            raise ProducerError("sem_classes.json: invalid class definition")
        classes[int(k)] = v
    known = np.array(sorted(classes), dtype=np.int32)
    sky_ids = np.array([k for k, v in classes.items() if v.upper() == "SKY"], dtype=np.int32)
    dynamic_ids = np.array([k for k, v in classes.items() if v.upper() in DYNAMIC_CLASSES], dtype=np.int32)

    rows, state_sha = _load_rows(clip)
    if cameras is not None:
        if isinstance(cameras, str):
            raise ProducerError("cameras must be a sequence of camera names")
        selected = list(cameras)
        if not selected or len(set(selected)) != len(selected) or any(c not in RIG for c in selected):
            raise ProducerError(f"cameras must be a non-empty unique selection from {', '.join(RIG)}")
        selected = [c for c in RIG if c in selected]
    else:
        selected = None
    anchor = "main" if selected is None or "main" in selected else selected[0]
    spot_j = _select_spot(rows, at_s, anchor)
    spot = rows[spot_j]["t"]
    start = spot - WINDOW_S
    first_j = bisect.bisect_left([r["t"] for r in rows], start - EPS)
    window = rows[first_j:spot_j + 1]
    _check_gaps([r["t"] for r in window], start, spot, "state")
    contexts = {(r["segment"], r["map"]) for r in window}
    if len(contexts) != 1:
        raise ProducerError("selected 15 s window crosses a recording segment or map boundary")

    if selected is None:
        selected = [
            c for c in RIG
            if any(c in r["cams"] or c + "_depth" in r["cams"] or c + "_sem" in r["cams"] for r in window)
        ]
    cams = {}
    counts = {}
    for name in selected:
        if name not in cam_cfgs:
            raise ProducerError(f"missing calibration for camera {name}")
        cams[name] = _Cam(cam_cfgs[name])
        counts[name] = 0

    # Report a stream that is absent throughout the window before reporting individual files.
    for name in selected:
        recorded = [r for r in window if name + "_depth" in r["cams"] or name + "_sem" in r["cams"]]
        for suffix, label in (("_depth", "depth"), ("_sem", "semantic")):
            key = name + suffix
            if not recorded:
                break
            available = False
            for r in recorded:
                e = r["cams"].get(key)
                if not isinstance(e, dict) or not isinstance(e.get("file"), str):
                    continue
                rel = e["file"]
                if ".." in PurePosixPath(rel.replace("\\", "/")).parts or PurePosixPath(rel).is_absolute():
                    available = True  # the per-file validation below rejects unsafe paths
                    break
                if (clip / rel).is_file():
                    available = True
                    break
            if not available:
                raise ProducerError(
                    f"missing required {label} stream for camera {name}: "
                    f"no {key} files exist in the selected 15 s window"
                )

    # Validate the complete window's stream inventory before decoding images.
    active_counts = 0
    for r in window:
        active = False
        cm = r["cams"]
        for name in selected:
            present = [key in cm for key in (name, name + "_depth", name + "_sem")]
            if not (present[1] or present[2]):
                continue
            for key, ok in zip((name, name + "_depth", name + "_sem"), present):
                if not ok:
                    raise ProducerError(f"frame {r['i']}: missing required stream {key}")
                _safe_file(clip, cm[key], f"frame {r['i']} {key}")
            cams[name].check_frame(cm[name], r["i"])
            counts[name] += 1
            active = True
        active_counts += int(active)
    for name in selected:
        if counts[name] == 0:
            raise ProducerError(
                f"missing required depth and semantic streams for camera {name}; "
                "select cameras explicitly with --cameras only if this is intended"
            )
    if active_counts > MAX_BEV_SLICES:
        raise ProducerError(f"too many BEV frames in 15 s window: {active_counts} > {MAX_BEV_SLICES}")
    _check_gaps(
        [r["t"] for r in window if anchor + "_depth" in r["cams"]],
        start, spot, f"{anchor} depth",
    )

    adapters = [] if bev_snapshots is None else adapt_bev_snapshots(bev_snapshots)
    for a in adapters:
        if a["t"] < start - EPS or a["t"] > spot + EPS:
            raise ProducerError("BEV snapshot timestamp is outside the selected 15 s window")
    adapter_times = [a["t"] for a in adapters]

    poses = np.stack([_ego_pose(r["ego"], ref, f"frame {r['i']} ego") for r in window])
    # Store memory relative to the first pose to preserve numerical range.
    origin = poses[0].copy()
    origin_inv = _inverse(origin)
    local_poses = np.stack([origin_inv @ p for p in poses])

    static = StaticWorldMemory(voxel_m=voxel_m, max_points=max_points)
    dynamic = StaticWorldMemory(voxel_m=voxel_m, max_points=max_points)
    depth_maps, supports, camera_times = {}, {}, {}
    latest_camera_frame = {
        name: j for j, r in enumerate(window) for name in selected
        if name + "_depth" in r["cams"]
    }
    grids, bev_times, bev_poses = [], [], []
    final_visible = _join([])
    semantic_seen: set[int] = set()

    for j, r in enumerate(window):
        t = r["t"]
        pose = local_poses[j]
        to_ego = _inverse(pose)
        cm = r["cams"]
        parts = []
        any_frame = False
        for name in selected:
            if name + "_depth" not in cm:
                continue
            any_frame = True
            cam = cams[name]
            rgb, depth, sem = _read_camera(clip, cm, cam, r["i"])
            unique = np.unique(sem)
            unknown = np.setdiff1d(unique, known, assume_unique=True)
            if len(unknown):
                raise ProducerError(f"frame {r['i']} {name}: unknown semantic class ids {unknown[:8].tolist()}")
            semantic_seen.update(int(x) for x in unique)

            if len(dynamic):
                old = dynamic.arrays()
                keep = _retain_hidden(old[0], to_ego, cam, depth)
                if not bool(np.all(keep)):
                    dynamic.filter(keep)

            moving = np.isin(sem, dynamic_ids)
            support = (depth > 0) & ~np.isin(sem, sky_ids)
            # Full-resolution exclusion of the ego body is computed only for the latest
            # conditioning image; sampled points are filtered below for every frame.
            gy, gx, ego_pts = cam.unproject(depth, stride)
            valid = support[gy, gx].reshape(-1)
            body = np.all((ego_pts >= EGO_LO) & (ego_pts <= EGO_HI), axis=1)
            valid &= ~body
            labels = sem[gy, gx].reshape(-1)
            colors = rgb[gy, gx].reshape(-1, 3)
            dyn = moving[gy, gx].reshape(-1)
            si = valid & ~dyn
            di = valid & dyn
            static.add(_apply(pose, ego_pts[si]), colors[si], labels[si], t)
            if np.any(di):
                dp = _apply(pose, ego_pts[di])
                parts.append((dp, colors[di].copy(), labels[di].copy(),
                              np.full(len(dp), t, dtype=np.float64)))

            if latest_camera_frame[name] == j:
                if stride == 1:
                    full_body = body.reshape(depth.shape)
                else:
                    full_body = _full_body_mask(cam, depth)
                cond_support = support & ~full_body
                if j != len(window) - 1:
                    # A stale side-camera object must not reappear as geometry at the spot.
                    cond_support &= ~moving
                depth_maps[name] = np.where(cond_support, depth, np.float32(0.0)).astype(np.float32)
                supports[name] = cond_support
            camera_times[name] = t
            del rgb, depth, sem, ego_pts

        static.expire(t)
        dynamic.expire(t)
        if any_frame:
            visible = _join(parts)
            hidden = dynamic.arrays()
            g = _render_bev(static.arrays(), hidden, visible, to_ego, t)
            ai = bisect.bisect_right(adapter_times, t + EPS) - 1
            if ai >= 0:
                _paint_snapshot(g, adapters[ai], t, poses[j])
            grids.append(g)
            bev_times.append(t)
            bev_poses.append(poses[j])
            for p in parts:
                dynamic.add(p[0], p[1], p[2], t)
            if j == len(window) - 1:
                final_visible = visible

    st = static.arrays()
    combined = _join([st, final_visible])
    n = len(combined[0])
    if n == 0:
        raise ProducerError("no usable 3D points in the selected 15 s window")
    order = np.argsort(combined[3], kind="stable")
    combined = tuple(a[order] for a in combined)
    thinning = static.thinning_events + dynamic.thinning_events
    if n > max_points:
        combined = tuple(a[_thin(n, max_points)] for a in combined)
        thinning += 1
        n = len(combined[0])

    spot_local_inv = _inverse(local_poses[-1])
    xyz = _apply(spot_local_inv, combined[0]).astype(np.float32)
    ages = spot - combined[3]
    confidence = np.clip(1.0 - 0.5 * ages / WINDOW_S, 0.0, 1.0).astype(np.float32)
    warnings = []
    if semantic_seen and all(
        classes[c].upper() in ("", "UNKNOWN", "SKY") for c in semantic_seen
    ):
        warnings.append(
            "semantic stream distinguishes only unknown and sky; dynamic objects cannot be separated"
        )
    late_camera = {
        name: float(spot - t) for name, t in camera_times.items()
    }
    for name, lag in late_camera.items():
        if lag > 3.0 + EPS:
            raise ProducerError(f"camera {name}: latest depth is stale ({lag:.3f} s before the spot)")

    clip_id = clip.name or "clip"
    meta = {
        "producer": PRODUCER_SCHEMA,
        "offline_only": True,
        "bev_is_driving_input": False,
        "source": "recorded simulation depth and semantics",
        "clock": "ego.sim_t",
        "window_start_s": float(start),
        "window_end_s": float(spot),
        "duration_s": WINDOW_S,
        "first_frame_index": int(window[0]["i"]),
        "spot_frame_index": int(window[-1]["i"]),
        "state_frame_count": len(window),
        "camera_frame_counts": counts,
        "camera_timestamps_s": camera_times,
        "camera_axes": "x_right_y_down_z_forward",
        "ego_axes": "x_right_y_forward_z_up",
        "pose_convention": "T_world_from_ego",
        "bev_axes": "slice ego frame; rows +y forward, columns +x right",
        "depth_units": "metres planar z; 0 = unsupported",
        "support_convention": "true = measured static surface or dynamic object visible at spot",
        "semantic_classes": {str(k): v for k, v in sorted(classes.items())},
        "vehicle_model": model,
        "vehicle_ref_m": [float(x) for x in ref],
        "stride": stride,
        "voxel_m": float(voxel_m),
        "max_points": max_points,
        "point_count": int(n),
        "thinning_events": int(thinning),
        "bev_snapshot_count": len(adapters),
        "state_sha256": state_sha,
        "source_metadata_sha256": {
            name: _sha(clip / name) for name in ("cameras.json", "sem_classes.json", "collect.json")
        },
        "warnings": warnings,
    }
    _, map_name = next(iter(contexts))
    if isinstance(map_name, str):
        meta["map"] = map_name

    return RvBundle(
        bundle_id=f"{clip_id}_frame_{window[-1]['i']}",
        clip_id=clip_id,
        spot_timestamp_s=float(spot),
        points=PointCloud3D(
            xyz=xyz,
            rgb=np.ascontiguousarray(combined[1], dtype=np.uint8),
            confidence=confidence,
            semantics=np.ascontiguousarray(combined[2], dtype=np.int32),
            timestamps_s=np.ascontiguousarray(combined[3], dtype=np.float64),
        ),
        bev_memory=BevMemory15s(
            grid=np.stack(grids).astype(np.float32, copy=False),
            timestamps_s=np.asarray(bev_times, dtype=np.float64),
            ego_poses_4x4=np.stack(bev_poses).astype(np.float64),
            bounds_m=BEV_BOUNDS,
            resolution_m=BEV_RESOLUTION_M,
            window_s=WINDOW_S,
            channel_names=BEV_CHANNELS,
        ),
        conditioning=ConditioningMaps(
            depth_maps=depth_maps,
            support_masks=supports,
            ego_pose_4x4=poses[-1].copy(),
            pose_trajectory_4x4=poses,
            pose_timestamps_s=np.asarray([r["t"] for r in window], dtype=np.float64),
            ground_plane=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        ),
        cameras=tuple(cams[name].cal for name in selected),
        extra_meta=meta,
    )


def _full_body_mask(cam: _Cam, depth: np.ndarray) -> np.ndarray:
    # Restrict the expensive check to near pixels; the ego body is within a few metres.
    mask = np.zeros(depth.shape, dtype=bool)
    ys, xs = np.nonzero((depth > 0) & (depth < 8.0))
    if len(ys):
        z = depth[ys, xs].astype(np.float64)
        fx, fy, cx, cy = cam.k
        p = np.stack([(xs + 0.5 - cx) / fx * z, (ys + 0.5 - cy) / fy * z, z], axis=1)
        e = _apply(cam.ext, p)
        inside = np.all((e >= EGO_LO) & (e <= EGO_HI), axis=1)
        mask[ys[inside], xs[inside]] = True
    return mask


def check_complete(bundle: RvBundle) -> None:
    """Check producer-level completeness in addition to the saver's integrity checks."""
    try:
        m = bundle.extra_meta
        if m.get("producer") != PRODUCER_SCHEMA:
            raise ProducerError("bundle was not created by the 15 s RV bundle producer")
        spot = float(bundle.spot_timestamp_s)
        start = _num(m.get("window_start_s"), "window_start_s")
        if abs((spot - start) - WINDOW_S) > EPS or m.get("duration_s") != WINDOW_S:
            raise ProducerError("bundle does not describe a 15 s window")
        bev = bundle.bev_memory
        cond = bundle.conditioning
        if bev.window_s != WINDOW_S or tuple(bev.channel_names) != BEV_CHANNELS:
            raise ProducerError("bundle BEV memory is incomplete")
        names = [c.name for c in bundle.cameras]
        if set(cond.depth_maps) != set(names) or set(cond.support_masks) != set(names):
            raise ProducerError("bundle is missing camera depth or support maps")
        p = bundle.points
        n = len(p.xyz)
        if n == 0 or any(a is None or len(a) != n for a in (p.rgb, p.confidence, p.semantics, p.timestamps_s)):
            raise ProducerError("bundle point attributes are incomplete")
        if m.get("point_count") != n:
            raise ProducerError("bundle point count does not match metadata")
        pt = cond.pose_timestamps_s
        if pt is None or len(pt) != m.get("state_frame_count"):
            raise ProducerError("bundle pose trajectory is incomplete")
        for name, ts in (("BEV", bev.timestamps_s), ("pose", pt)):
            if len(ts) < 2 or not bool(np.all(np.diff(ts) > 0)):
                raise ProducerError(f"bundle {name} timestamps are not strictly increasing")
            if abs(float(ts[-1]) - spot) > EPS:
                raise ProducerError(f"bundle {name} timestamps do not end at the spot")
        for name, ts in (("BEV", bev.timestamps_s), ("pose", pt), ("point", p.timestamps_s)):
            if float(np.min(ts)) < start - EPS or float(np.max(ts)) > spot + EPS:
                raise ProducerError(f"bundle {name} timestamps are outside the 15 s window")
    except ProducerError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ProducerError(f"incomplete bundle: {exc}") from exc


def load_produced_bundle(bundle_dir: str | Path) -> RvBundle:
    try:
        b = load_rv_bundle(bundle_dir, verify_checksums=True)
        check_complete(b)
        return b
    except ProducerError:
        raise
    except (BundleError, OSError, ValueError, KeyError, TypeError) as exc:
        raise ProducerError(f"cannot load bundle {bundle_dir}: {exc}") from exc


def summarize_bundle(bundle: RvBundle, bundle_dir: str | Path, status: str) -> dict:
    out = Path(bundle_dir)
    m = bundle.extra_meta
    return {
        "status": status,
        "bundle": str(out),
        "clip_id": bundle.clip_id,
        "duration_s": float(m["duration_s"]),
        "spot_timestamp_s": float(bundle.spot_timestamp_s),
        "state_frames": int(len(bundle.conditioning.pose_timestamps_s)),
        "bev_frames": int(len(bundle.bev_memory.timestamps_s)),
        "point_count": int(len(bundle.points.xyz)),
        "cameras": [c.name for c in bundle.cameras],
        "camera_frame_counts": dict(m["camera_frame_counts"]),
        "bev_channels": list(bundle.bev_memory.channel_names),
        "disk_bytes": int(sum((out / f).stat().st_size for f in ("manifest.json", "payload.npz"))),
        "payload_sha256": _sha(out / "payload.npz"),
        "warnings": list(m["warnings"]),
    }


def produce_bundle(
    clip_dir: str | Path,
    out_dir: str | Path,
    *,
    enabled: bool = False,
    at_s: float | None = None,
    cameras: Sequence[str] | None = None,
    stride: int = 8,
    voxel_m: float = 0.25,
    max_points: int = 200_000,
    vehicle_jbeam: str | Path | None = None,
    bev_snapshots: Iterable[Any] | None = None,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
) -> dict:
    """Create and verify a new 15 s bundle. Never overwrites an existing destination."""
    if enabled is not True:
        raise ProducerError("RV bundle producer is opt-in; enable it explicitly")
    stage = None
    created_parents: list[Path] = []
    published = False
    try:
        stride = _int(stride, "stride", 1, 1024)
        voxel_m = _num(voxel_m, "voxel_m")
        if voxel_m <= 0:
            raise ProducerError("voxel_m must be positive")
        max_points = _int(max_points, "max_points", 1, DEFAULT_MAX_POINTS)
        max_bundle_bytes = _int(max_bundle_bytes, "max_bundle_bytes", 1)
        clip = Path(clip_dir)
        out = Path(out_dir)
        if not clip.is_dir():
            raise ProducerError(f"missing clip directory: {clip}")
        if os.path.lexists(out):
            raise ProducerError(f"output already exists: {out}")
        cr, ort = clip.resolve(), out.resolve()
        if ort == cr or cr in ort.parents:
            raise ProducerError("output directory must not be inside the input clip")

        bundle = _build(clip, at_s, cameras, stride, voxel_m, max_points, vehicle_jbeam, bev_snapshots)
        check_complete(bundle)

        parent = out.parent
        missing = []
        p = parent
        while not p.exists():
            missing.append(p)
            p = p.parent
        for p in reversed(missing):
            p.mkdir()
            created_parents.append(p)
        stage = Path(tempfile.mkdtemp(prefix=".rv-save-", dir=str(parent)))
        staged = stage / "bundle"
        save_rv_bundle(bundle, staged, max_bundle_bytes=max_bundle_bytes)
        expected_n = len(bundle.points.xyz)
        del bundle
        loaded = load_produced_bundle(staged)
        if len(loaded.points.xyz) != expected_n:
            raise ProducerError("saved bundle point count changed on reload")
        summary = summarize_bundle(loaded, staged, "saved")
        del loaded
        if os.path.lexists(out):
            raise ProducerError(f"output already exists: {out}")
        os.rename(staged, out)
        published = True
        summary["bundle"] = str(out)
        return summary
    except BaseException as exc:
        if isinstance(exc, ProducerError):
            raise
        if isinstance(exc, (BundleError, OSError, ValueError, KeyError, TypeError, IndexError,
                            AttributeError, OverflowError, ImportError)):
            raise ProducerError(f"cannot produce RV bundle: {exc}") from exc
        raise
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        if not published:
            for p in reversed(created_parents):
                try:
                    p.rmdir()
                except OSError:
                    pass
