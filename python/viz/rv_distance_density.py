"""Distance-adaptive point density sampler and far-field multi-frame accumulator.

Standalone, purely additive helper for Reality View 3D splatting. Pure Python
stdlib + NumPy (no torch, cv2, beamngpy, scipy). Imports no safety-path module
(heartbeat / AEB / engage / frame_gate / supervisor).

Coordinate conventions (GVD ``cameras.json`` / ``state.jsonl``):
- Ego frame: ``+X`` right, ``+Y`` forward, ``+Z`` up, metres from the vehicle origin.
- World frame: the recorder map frame (``ego.pos`` / ``ego.dir`` / ``ego.up``).
- Range of a point = Euclidean distance from the ego origin (overflow-safe norm).

Pieces
------
1. ``DistanceAdaptiveSampler`` / ``sample_distance_adaptive``: distance-stratified
   angular-cell thinning. Every range band has its own angular cell size in
   degrees (near cells are coarser, so the redundant close foreground is thinned
   hardest) and its own radial bin. One deterministic representative per
   (band, camera-or-group, angular cell, radial bin) survives: highest
   confidence, then highest camera priority, then closest to the cell centre,
   then lowest input index. A global ``max_points`` budget is split across bands
   by band weights (water-filling), so the near field can never starve the far
   field; within a band survivors are picked by nested (bit-reversed) angular
   stratification so they stay spread out.
2. Narrow-camera priority: at range >= ``narrow_priority_min_dist_m`` a cell that
   holds any narrow-camera point drops the lower-resolution cameras' points of
   that same cell; cells without narrow coverage keep them (no holes).
3. ``FarFieldAccumulator``: stores mid/far points in the WORLD frame (one
   transform at ingest, no repeated re-projection drift) and maps them into the
   current ego frame on query. TTL / max-frame eviction, support-count and
   free-space pruning of dynamic ghosts, deterministic cap eviction, strict
   ``max_buffer_points`` / ``max_memory_bytes`` caps.
4. ``compute_density_metrics``: per-band counts, BEV pts/m^2, pts/m^3, angular
   pts/deg^2, narrow share, far/near density ratio, CV and max/min band ratio.

Everything is deterministic (no RNG). Returned arrays are fresh copies.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RIG_CAMERAS: tuple[str, ...] = (
    "narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear",
)

#: Angular resolution (focal px * pi/180) of the GVD 8-cam rig, from the real
#: clips' cameras.json intrinsics. Higher = sharper = higher priority.
DEFAULT_CAMERA_ANGULAR_RES: dict[str, float] = {
    "narrow": 1270.164109 * math.pi / 180.0,
    "main": 785.004628 * math.pi / 180.0,
    "repeatL": 457.132637 * math.pi / 180.0,
    "repeatR": 457.132637 * math.pi / 180.0,
    "pillarL": 374.557 * math.pi / 180.0,
    "pillarR": 374.557 * math.pi / 180.0,
    "rear": 214.515647 * math.pi / 180.0,
    "wide": 184.131114 * math.pi / 180.0,
}
_UNKNOWN_CAMERA_RES = 1.0

_ORTHO_TOL = 1e-6
_DET_TOL = 1e-6
_BOTTOM_TOL = 1e-9
_KEY_LIMIT = 2.0 ** 62


class DistanceDensityError(ValueError):
    """Invalid input to the sampler / accumulator / metrics."""


# ------------------------------------------------------------------ validation


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str) -> float:
    if _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise DistanceDensityError(f"{name} must be a real number, got {type(x).__name__}")
    try:
        v = float(x)
    except OverflowError as exc:  # Python int beyond the float64 range (e.g. 10**400)
        raise DistanceDensityError(f"{name} is too large to represent as a finite float") from exc
    if not math.isfinite(v):
        raise DistanceDensityError(f"{name} must be finite, got {v!r}")
    return v


def _positive(x: Any, name: str) -> float:
    v = _real(x, name)
    if v <= 0.0:
        raise DistanceDensityError(f"{name} must be > 0, got {v!r}")
    return v


def _non_negative(x: Any, name: str) -> float:
    v = _real(x, name)
    if v < 0.0:
        raise DistanceDensityError(f"{name} must be >= 0, got {v!r}")
    return v


def _int(x: Any, name: str, minimum: int | None = None) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise DistanceDensityError(f"{name} must be an int, got {type(x).__name__}")
    v = int(x)
    if v.bit_length() > 62:  # must fit platform index / size_t ranges used downstream
        raise DistanceDensityError(f"{name} is too large, got an int with {v.bit_length()} bits")
    if minimum is not None and v < minimum:
        raise DistanceDensityError(f"{name} must be >= {minimum}, got {v}")
    return v


def _flag(x: Any, name: str) -> bool:
    if not _is_bool(x):
        raise DistanceDensityError(f"{name} must be a bool, got {type(x).__name__}")
    return bool(x)


def _camera_name(x: Any, name: str = "camera name") -> str:
    if isinstance(x, np.str_):
        x = str(x)
    if not isinstance(x, str):
        raise DistanceDensityError(f"{name} must be a str, got {type(x).__name__}")
    if not x or x.strip() != x:
        raise DistanceDensityError(
            f"{name} must be non-empty without leading/trailing whitespace, got {x!r}")
    return x


def _float_array(x: Any, name: str) -> np.ndarray:
    if _is_bool(x) or x is None:
        raise DistanceDensityError(f"{name} must be a numeric array, got {type(x).__name__}")
    try:
        arr = np.asarray(x)
    except Exception as exc:
        raise DistanceDensityError(f"{name} is not a rectangular array") from exc
    if arr.dtype.kind not in "iuf":
        raise DistanceDensityError(f"{name} must be a real numeric array, got dtype {arr.dtype}")
    out = arr.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise DistanceDensityError(f"{name} must be finite (no NaN/inf)")
    return out


def _points_array(points: Any, name: str = "points") -> np.ndarray:
    if isinstance(points, (list, tuple)) and len(points) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    arr = _float_array(points, name)
    if arr.ndim == 2 and arr.shape[0] == 0 and arr.shape[1] in (0, 3):
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise DistanceDensityError(f"{name} must have shape (N, 3), got {arr.shape}")
    return arr


def _camera_list(cameras: Any, n: int, name: str = "cameras") -> list[str] | None:
    if cameras is None:
        return None
    if isinstance(cameras, (str, bytes)):
        raise DistanceDensityError(f"{name} must be a sequence of names, not a single string")
    if isinstance(cameras, np.ndarray):
        if cameras.ndim != 1:
            raise DistanceDensityError(f"{name} must be 1-D")
        seq = cameras.tolist()
    elif isinstance(cameras, (list, tuple)):
        seq = list(cameras)
    else:
        try:
            seq = list(cameras)
        except TypeError as exc:
            raise DistanceDensityError(f"{name} must be a sequence of camera names") from exc
    if len(seq) != n:
        raise DistanceDensityError(f"{name} length {len(seq)} != number of points {n}")
    # Fast path: distinct names via a set (cheap when all elements are plain str).
    try:
        distinct = set(seq)
    except TypeError:
        distinct = None
    if distinct is not None and all(isinstance(u, str) for u in distinct):
        for u in distinct:
            if not u or u.strip() != u:
                i = seq.index(u)
                raise DistanceDensityError(
                    f"{name}[{i}] must be non-empty without leading/trailing whitespace, got {u!r}")
        return seq
    # Generic path: validate each distinct object once; report the first offending index.
    verdict: dict[Any, bool] = {}
    for i, c in enumerate(seq):
        k = c if isinstance(c, str) else ("__id__", id(c))
        v = verdict.get(k)
        if v is None:
            v = isinstance(c, str) and len(c) > 0 and c.strip() == c
            verdict[k] = v
        if not v:
            _camera_name(c, f"{name}[{i}]")
            raise DistanceDensityError(f"{name}[{i}] invalid camera name {c!r}")
    return seq


def _confidence_array(conf: Any, n: int) -> np.ndarray:
    if conf is None:
        return np.ones(n, dtype=np.float64)
    arr = _float_array(conf, "confidence")
    if arr.ndim != 1 or arr.shape[0] != n:
        raise DistanceDensityError(f"confidence must have shape ({n},), got {arr.shape}")
    if np.any(arr < 0.0):
        raise DistanceDensityError("confidence must be >= 0")
    return arr


def _safe_norm(v: np.ndarray, axis: int = -1) -> np.ndarray:
    """Overflow/underflow-safe Euclidean norm (scale by max-abs first)."""
    a = np.abs(np.asarray(v, dtype=np.float64))
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(m > 0.0, m, 1.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        scaled = a / m_safe
        n = np.sqrt(np.sum(scaled * scaled, axis=axis)) * np.squeeze(m, axis=axis)
    return np.where(np.squeeze(m, axis=axis) > 0.0, n, 0.0)


def _ranges(points: np.ndarray) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(_safe_norm(points, axis=1), dtype=np.float64)


def validate_se3(pose: Any, name: str = "pose") -> np.ndarray:
    """Validate a 4x4 rigid transform; return a fresh float64 copy.

    Finite entries, bottom row [0, 0, 0, 1], orthonormal rotation block and
    det(R) == +1 (reflections rejected).
    """
    arr = _float_array(pose, name)
    if arr.shape != (4, 4):
        raise DistanceDensityError(f"{name} must be a 4x4 matrix, got shape {arr.shape}")
    b = arr[3]
    if not (abs(b[0]) <= _BOTTOM_TOL and abs(b[1]) <= _BOTTOM_TOL
            and abs(b[2]) <= _BOTTOM_TOL and abs(b[3] - 1.0) <= _BOTTOM_TOL):
        raise DistanceDensityError(f"{name} bottom row must be [0, 0, 0, 1], got {b.tolist()}")
    rot = arr[:3, :3]
    cn = _safe_norm(rot, axis=0)
    if np.any(np.abs(cn - 1.0) > _ORTHO_TOL):
        raise DistanceDensityError(f"{name} rotation columns must be unit length, got {cn.tolist()}")
    gram = rot.T @ rot
    if np.max(np.abs(gram - np.eye(3))) > 10.0 * _ORTHO_TOL:
        raise DistanceDensityError(f"{name} rotation block is not orthonormal")
    det = float(np.linalg.det(rot))
    if not math.isfinite(det) or abs(det - 1.0) > _DET_TOL:
        raise DistanceDensityError(f"{name} rotation det must be +1, got {det}")
    return arr.copy()


def invert_se3(t: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    rt = t[:3, :3].T
    out[:3, :3] = rt
    out[:3, 3] = -(rt @ t[:3, 3])
    return out


def _apply_se3(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = pts @ t[:3, :3].T + t[:3, 3]
    if not np.all(np.isfinite(out)):
        raise DistanceDensityError("pose transform overflowed to non-finite coordinates")
    return out


def ego_pose_from_state(pos: Any, direction: Any, up: Any) -> np.ndarray:
    """Ego-to-world 4x4 from state.jsonl ego.pos / ego.dir / ego.up.

    Ego axes in world: +X = dir x up, +Y = dir, +Z = up (as
    ``python/train/occ_labels.world_to_ego``).
    """
    p = _float_array(pos, "pos").reshape(-1)
    f = _float_array(direction, "direction").reshape(-1)
    u = _float_array(up, "up").reshape(-1)
    if p.shape != (3,) or f.shape != (3,) or u.shape != (3,):
        raise DistanceDensityError("pos, direction and up must be length-3 vectors")
    fn = float(_safe_norm(f))
    un = float(_safe_norm(u))
    if not fn > 0.0:
        raise DistanceDensityError("direction must be non-zero")
    if not un > 0.0:
        raise DistanceDensityError("up must be non-zero")
    fwd = f / fn
    uu = u / un
    right = np.cross(fwd, uu)
    rn = float(_safe_norm(right))
    if not rn > 1e-9:
        raise DistanceDensityError("direction and up must not be parallel")
    right = right / rn
    uu = np.cross(right, fwd)
    t = np.eye(4)
    t[:3, 0] = right
    t[:3, 1] = fwd
    t[:3, 2] = uu
    t[:3, 3] = p
    return validate_se3(t, "ego pose")


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class BandSpec:
    """One range band [min_m, max_m) with its thinning cell sizes."""

    name: str
    min_m: float
    max_m: float
    cell_deg: float
    radial_bin_m: float
    weight: float = 1.0

    def __post_init__(self) -> None:
        _camera_name(self.name, "band name")
        lo = _non_negative(self.min_m, f"band {self.name} min_m")
        if _is_bool(self.max_m) or not isinstance(self.max_m, (int, float, np.integer, np.floating)):
            raise DistanceDensityError(f"band {self.name} max_m must be a real number")
        try:
            hi = float(self.max_m)
        except OverflowError as exc:
            if int(self.max_m) < 0:
                raise DistanceDensityError(f"band {self.name} max_m must be > min_m") from exc
            hi = math.inf  # +10**400 is just "unbounded", same as inf
            object.__setattr__(self, "max_m", math.inf)  # store as inf so later float() calls are safe
        if math.isnan(hi) or hi <= lo:
            raise DistanceDensityError(f"band {self.name} max_m must be > min_m")
        cd = _positive(self.cell_deg, f"band {self.name} cell_deg")
        if cd > 180.0:
            raise DistanceDensityError(f"band {self.name} cell_deg must be <= 180")
        _positive(self.radial_bin_m, f"band {self.name} radial_bin_m")
        _positive(self.weight, f"band {self.name} weight")


DEFAULT_BANDS: tuple[BandSpec, ...] = (
    BandSpec("near", 0.0, 15.0, 0.60, 1.0, 1.0),
    BandSpec("mid", 15.0, 35.0, 0.30, 2.0, 1.0),
    BandSpec("far", 35.0, math.inf, 0.15, 4.0, 1.0),
)


def _check_bands(bands: Any) -> tuple[BandSpec, ...]:
    if isinstance(bands, (str, bytes)) or not isinstance(bands, (list, tuple)):
        raise DistanceDensityError("bands must be a list/tuple of BandSpec")
    bl = tuple(bands)
    if not bl:
        raise DistanceDensityError("bands must not be empty")
    names: set[str] = set()
    for b in bl:
        if not isinstance(b, BandSpec):
            raise DistanceDensityError(f"bands entries must be BandSpec, got {type(b).__name__}")
        if b.name in names:
            raise DistanceDensityError(f"duplicate band name {b.name!r}")
        names.add(b.name)
    if float(bl[0].min_m) != 0.0:
        raise DistanceDensityError("first band must start at 0 m")
    for a, b in zip(bl, bl[1:]):
        if float(a.max_m) != float(b.min_m):
            raise DistanceDensityError(
                f"bands must be contiguous: {a.name} ends at {a.max_m}, {b.name} starts at {b.min_m}")
    if not math.isinf(float(bl[-1].max_m)) or float(bl[-1].max_m) < 0:
        raise DistanceDensityError("last band must end at +inf")
    return bl


def _res_mapping(m: Any, name: str) -> dict[str, float] | None:
    if m is None:
        return None
    if not isinstance(m, Mapping):
        raise DistanceDensityError(f"{name} must be a mapping of camera name -> value")
    out: dict[str, float] = {}
    for k, v in m.items():
        out[_camera_name(k, f"{name} key")] = _positive(v, f"{name}[{k!r}]")
    return out


def _name_seq(v: Any, name: str) -> tuple[str, ...]:
    if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
        raise DistanceDensityError(f"{name} must be a list/tuple of names")
    out = tuple(_camera_name(c, f"{name} entry") for c in v)
    if len(set(out)) != len(out):
        raise DistanceDensityError(f"{name} has duplicates")
    return out


@dataclass(frozen=True)
class DensityConfig:
    """Sampler configuration (strictly validated on construction)."""

    bands: tuple[BandSpec, ...] = DEFAULT_BANDS
    max_points: int | None = None
    narrow_cameras: tuple[str, ...] = ("narrow", "front_narrow")
    narrow_priority_min_dist_m: float = 25.0
    narrow_priority: bool = True
    camera_angular_resolution: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bands", _check_bands(self.bands))
        if self.max_points is not None:
            _int(self.max_points, "max_points", minimum=1)
        object.__setattr__(self, "narrow_cameras", _name_seq(self.narrow_cameras, "narrow_cameras"))
        _non_negative(self.narrow_priority_min_dist_m, "narrow_priority_min_dist_m")
        _flag(self.narrow_priority, "narrow_priority")
        object.__setattr__(self, "camera_angular_resolution",
                           _res_mapping(self.camera_angular_resolution, "camera_angular_resolution"))


# ------------------------------------------------------------------ geometry helpers


def _angles_deg(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (from +Y toward +X) and elevation, degrees, overflow-safe."""
    if points.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    m = np.max(np.abs(points), axis=1)
    ms = np.where(m > 0.0, m, 1.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s = points / ms[:, None]
    horiz = np.hypot(s[:, 0], s[:, 1])
    az = np.degrees(np.arctan2(s[:, 0], s[:, 1]))
    el = np.degrees(np.arctan2(s[:, 2], horiz))
    return az, el


def _band_index(r: np.ndarray, bands: Sequence[BandSpec]) -> np.ndarray:
    edges = np.array([float(b.min_m) for b in bands[1:]], dtype=np.float64)
    if edges.size == 0 or r.size == 0:
        return np.zeros(r.shape[0], dtype=np.int64)
    return np.searchsorted(edges, r, side="right").astype(np.int64)


def _bin(values: np.ndarray, size: Any, name: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q = np.floor(np.asarray(values, dtype=np.float64) / size)
    if q.size and (not np.all(np.isfinite(q)) or np.any(np.abs(q) > _KEY_LIMIT)):
        raise DistanceDensityError(f"{name}: coordinate/size ratio too large for binning")
    return q.astype(np.int64)


def _cell_keys(points: np.ndarray, r: np.ndarray, bands: Sequence[BandSpec]):
    n = r.shape[0]
    band = _band_index(r, bands)
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return band, z, z, z, np.zeros(0)
    az, el = _angles_deg(points)
    cell = np.array([float(b.cell_deg) for b in bands])[band]
    rbin = np.array([float(b.radial_bin_m) for b in bands])[band]
    iaz = _bin(az, cell, "angular cell")
    iel = _bin(el, cell, "angular cell")
    ir = _bin(r, rbin, "radial bin")
    faz = az / cell - iaz
    fel = el / cell - iel
    fr = r / rbin - ir
    centre = (faz - 0.5) ** 2 + (fel - 0.5) ** 2 + (fr - 0.5) ** 2
    return band, iaz, iel, ir, centre


def _group_ids(columns: Sequence[np.ndarray]) -> np.ndarray:
    n = columns[0].shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cols = [np.ascontiguousarray(np.asarray(c, dtype=np.int64)) for c in columns]
    # shift each column to >= 0 and pack into one integer key when it fits in 63 bits
    shifts = []
    bits = 0
    for c in cols:
        lo = int(c.min())
        span = int(c.max()) - lo
        b = max(1, span.bit_length())
        shifts.append((lo, bits))
        bits += b
    if bits <= 62:
        key = np.zeros(n, dtype=np.int64)
        for c, (lo, sh) in zip(cols, shifts):
            key |= (c - lo) << sh
        _, inv = np.unique(key, return_inverse=True)
        return np.asarray(inv, dtype=np.int64).reshape(n)
    keys = np.stack(cols, axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    return np.asarray(inv, dtype=np.int64).reshape(n)


def _priority_vector(cams: list[str] | None, n: int, res_override: Mapping[str, float] | None) -> np.ndarray:
    if cams is None:
        return np.ones(n, dtype=np.float64)
    table = dict(DEFAULT_CAMERA_ANGULAR_RES)
    if res_override:
        table.update(res_override)
    uniq = list(dict.fromkeys(cams))
    lut = {c: table.get(c, _UNKNOWN_CAMERA_RES) for c in uniq}
    codes = {c: i for i, c in enumerate(uniq)}
    idx = np.fromiter((codes[c] for c in cams), dtype=np.int64, count=n)
    vals = np.array([lut[c] for c in uniq], dtype=np.float64)
    return vals[idx] if n else np.zeros(0, dtype=np.float64)


def _is_narrow(cams: list[str] | None, n: int, narrow: Sequence[str]) -> np.ndarray:
    if cams is None:
        return np.zeros(n, dtype=bool)
    ns = set(narrow)
    uniq = list(dict.fromkeys(cams))
    codes = {c: i for i, c in enumerate(uniq)}
    idx = np.fromiter((codes[c] for c in cams), dtype=np.int64, count=n)
    vals = np.array([c in ns for c in uniq], dtype=bool)
    return vals[idx] if n else np.zeros(0, dtype=bool)


def _rank_compress(x: np.ndarray) -> np.ndarray:
    """Map values to 0..k-1 in sorted order (k = number of distinct values)."""
    _, inv = np.unique(x, return_inverse=True)
    return np.asarray(inv, dtype=np.int64).reshape(x.shape[0])


def _spread_order(iaz: np.ndarray, iel: np.ndarray, ir: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Deterministic order whose prefixes stay spread over angle (azimuth AND elevation).

    1. Distinct angular cells (iaz, iel) are ordered by a Morton key built from the
       bit-reversed, rank-compressed azimuth/elevation cell indices. Rank
       compression keeps the key within 2 * ceil(log2(n)) bits for any cell size,
       so there is no wide-span fallback to plain angular order.
    2. Within an angular cell the radial bins are ranked (nearest first).
    3. Points are taken round-robin over angular cells: all cells contribute
       their first radial sample (in spread cell order) before any cell
       contributes a second one. So a prefix never spends the budget on radial
       copies of a few angular cells.
    """
    n = iaz.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    ra_idx = _rank_compress(iaz)
    re_idx = _rank_compress(iel)
    bits = max(1, int(max(int(ra_idx.max()), int(re_idx.max()))).bit_length())

    def rev(x: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            out |= ((x >> b) & 1) << (bits - 1 - b)
        return out

    ra = rev(ra_idx)
    re_ = rev(re_idx)
    key = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        key |= ((ra >> b) & 1) << (2 * b)
        key |= ((re_ >> b) & 1) << (2 * b + 1)
    # angular cell ids, and spread rank of each cell
    cell = _group_ids([iaz, iel])
    ncell = int(cell.max()) + 1
    cell_key = np.zeros(ncell, dtype=np.int64)
    cell_key[cell] = key
    cell_rank = np.empty(ncell, dtype=np.int64)
    cell_rank[np.argsort(cell_key, kind="stable")] = np.arange(ncell)
    # radial rank within the angular cell (by radial bin, then tie)
    order = np.lexsort((tie, ir, cell))
    radial_rank = np.empty(n, dtype=np.int64)
    cs = cell[order]
    starts = np.ones(n, dtype=bool)
    starts[1:] = cs[1:] != cs[:-1]
    pos = np.arange(n)
    start_pos = np.maximum.accumulate(np.where(starts, pos, 0))
    radial_rank[order] = pos - start_pos
    return np.lexsort((tie, cell_rank[cell], radial_rank))


def _allocate(counts: Sequence[int], weights: Sequence[float], budget: int) -> list[int]:
    """Water-filling: split budget by weights; surplus of small bands goes to the others."""
    nb = len(counts)
    alloc = [0] * nb
    remaining = int(budget)
    active = [i for i in range(nb) if counts[i] > 0]
    while remaining > 0 and active:
        wsum = math.fsum(float(weights[i]) for i in active)
        share = {i: remaining * float(weights[i]) / wsum for i in active}
        base = {i: int(math.floor(share[i])) for i in active}
        left = remaining - sum(base.values())
        for i in sorted(active, key=lambda i: (-(share[i] - base[i]), i))[:left]:
            base[i] += 1
        progressed = False
        full = []
        for i in active:
            give = min(base[i], counts[i] - alloc[i])
            if give > 0:
                progressed = True
            alloc[i] += give
            remaining -= give
            if alloc[i] >= counts[i]:
                full.append(i)
        active = [i for i in active if i not in full]
        if not progressed:
            for i in sorted(active, key=lambda i: (-float(weights[i]), i)):
                if remaining <= 0:
                    break
                if alloc[i] < counts[i]:
                    alloc[i] += 1
                    remaining -= 1
            break
    return alloc


# ------------------------------------------------------------------ sampler


@dataclass
class SampleResult:
    """Output of the sampler. Arrays are fresh copies; ``indices`` index the input."""

    points: np.ndarray
    indices: np.ndarray
    cameras: list[str] | None
    confidence: np.ndarray
    ranges_m: np.ndarray
    bands: list[str]
    input_count: int
    suppressed_by_narrow: int
    band_names: tuple[str, ...]
    band_input_counts: tuple[int, ...]
    band_output_counts: tuple[int, ...]

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_count": int(self.input_count),
            "output_count": int(self.points.shape[0]),
            "suppressed_by_narrow": int(self.suppressed_by_narrow),
            "bands": {
                n: {"input": int(i), "output": int(o)}
                for n, i, o in zip(self.band_names, self.band_input_counts, self.band_output_counts)
            },
        }


class DistanceAdaptiveSampler:
    """Distance-stratified angular-cell thinning with narrow-camera priority."""

    def __init__(self, config: DensityConfig | None = None) -> None:
        if config is None:
            config = DensityConfig()
        if not isinstance(config, DensityConfig):
            raise DistanceDensityError(f"config must be a DensityConfig, got {type(config).__name__}")
        self.config = config

    def sample(self, points: Any, cameras: Any = None, confidence: Any = None,
               max_points: int | None = None) -> SampleResult:
        cfg = self.config
        pts = _points_array(points)
        n = int(pts.shape[0])
        cams = _camera_list(cameras, n)
        conf = _confidence_array(confidence, n)
        budget = cfg.max_points if max_points is None else _int(max_points, "max_points", minimum=1)
        bands = cfg.bands
        nb = len(bands)
        names = tuple(b.name for b in bands)

        r = _ranges(pts)
        band, iaz, iel, ir, centre = _cell_keys(pts, r, bands)
        prio = _priority_vector(cams, n, cfg.camera_angular_resolution)
        narrow = _is_narrow(cams, n, cfg.narrow_cameras)
        idx = np.arange(n, dtype=np.int64)

        eligible = np.ones(n, dtype=bool)
        suppressed = 0
        if cfg.narrow_priority and cams is not None and n:
            zone = r >= float(cfg.narrow_priority_min_dist_m)
            cell = _group_ids([band, iaz, iel, ir])
            ncell = int(cell.max()) + 1
            has_narrow = np.zeros(ncell, dtype=bool)
            sel_n = narrow & zone
            has_narrow[cell[sel_n]] = True
            drop = zone & ~narrow & has_narrow[cell]
            eligible &= ~drop
            suppressed = int(np.count_nonzero(drop))

        if cams is None or cfg.narrow_priority:
            cam_group = np.zeros(n, dtype=np.int64)
        else:
            _, inv = np.unique(np.array(cams, dtype=str), return_inverse=True)
            cam_group = np.asarray(inv, dtype=np.int64).reshape(n)

        keep = np.zeros(n, dtype=bool)
        cand = np.flatnonzero(eligible)
        if cand.size:
            grp = _group_ids([band[cand], iaz[cand], iel[cand], ir[cand], cam_group[cand]])
            order = np.lexsort((idx[cand], centre[cand], -prio[cand], -conf[cand], grp))
            g_sorted = grp[order]
            first = np.ones(g_sorted.shape[0], dtype=bool)
            first[1:] = g_sorted[1:] != g_sorted[:-1]
            keep[cand[order[first]]] = True

        kept = np.flatnonzero(keep)
        if budget is not None and kept.size > budget:
            counts = [int(np.count_nonzero(band[kept] == b)) for b in range(nb)]
            alloc = _allocate(counts, [float(b.weight) for b in bands], int(budget))
            sel = []
            for b in range(nb):
                kb = kept[band[kept] == b]
                if kb.size <= alloc[b]:
                    sel.append(kb)
                elif alloc[b] > 0:
                    so = _spread_order(iaz[kb], iel[kb], ir[kb], idx[kb])
                    sel.append(kb[so[: alloc[b]]])
            kept = np.concatenate(sel).astype(np.int64) if sel else np.zeros(0, np.int64)

        if kept.size:
            o = np.lexsort((idx[kept], ir[kept], iel[kept], iaz[kept], band[kept]))
            kept = kept[o]
        out_counts = tuple(int(np.count_nonzero(band[kept] == b)) for b in range(nb))
        in_counts = tuple(int(np.count_nonzero(band == b)) for b in range(nb))
        return SampleResult(
            points=pts[kept].copy(),
            indices=kept.copy(),
            cameras=None if cams is None else [cams[i] for i in kept.tolist()],
            confidence=conf[kept].copy(),
            ranges_m=r[kept].copy(),
            bands=[names[b] for b in band[kept].tolist()],
            input_count=n,
            suppressed_by_narrow=suppressed,
            band_names=names,
            band_input_counts=in_counts,
            band_output_counts=out_counts,
        )


def sample_distance_adaptive(points: Any, cameras: Any = None, confidence: Any = None,
                             config: DensityConfig | None = None,
                             max_points: int | None = None) -> SampleResult:
    """Functional wrapper around :class:`DistanceAdaptiveSampler`."""
    return DistanceAdaptiveSampler(config).sample(points, cameras, confidence, max_points)


# ------------------------------------------------------------------ accumulator


@dataclass(frozen=True)
class AccumulatorConfig:
    """Configuration of :class:`FarFieldAccumulator` (strictly validated).

    ``min_support_frames``: an old point whose world voxel was observed in fewer
    distinct buffered frames is a dynamic candidate; it is removed only if the
    latest frame also saw *through* its location (free-space contradiction), or
    if ``drop_unconfirmed`` is True (aggressive: also removes old points that are
    simply unobserved / out of view).
    """

    accum_min_dist_m: float = 20.0
    max_age_s: float | None = 3.0
    max_frames: int | None = 10
    max_buffer_points: int = 400_000
    max_memory_bytes: int = 64 * 1024 * 1024
    support_voxel_m: float = 0.75
    min_support_frames: int = 2
    dynamic_pruning: bool = True
    drop_unconfirmed: bool = False
    occlusion_cell_deg: float = 0.5
    occlusion_margin_m: float = 1.0
    occlusion_rel_margin: float = 0.05
    pose_convention: str = "ego_to_world"

    def __post_init__(self) -> None:
        _non_negative(self.accum_min_dist_m, "accum_min_dist_m")
        if self.max_age_s is not None:
            _positive(self.max_age_s, "max_age_s")
        if self.max_frames is not None:
            _int(self.max_frames, "max_frames", minimum=1)
        if self.max_age_s is None and self.max_frames is None:
            raise DistanceDensityError("at least one of max_age_s / max_frames must be set")
        _int(self.max_buffer_points, "max_buffer_points", minimum=1)
        _int(self.max_memory_bytes, "max_memory_bytes", minimum=1)
        _positive(self.support_voxel_m, "support_voxel_m")
        _int(self.min_support_frames, "min_support_frames", minimum=1)
        _flag(self.dynamic_pruning, "dynamic_pruning")
        _flag(self.drop_unconfirmed, "drop_unconfirmed")
        cd = _positive(self.occlusion_cell_deg, "occlusion_cell_deg")
        if cd > 180.0:
            raise DistanceDensityError("occlusion_cell_deg must be <= 180")
        _non_negative(self.occlusion_margin_m, "occlusion_margin_m")
        _non_negative(self.occlusion_rel_margin, "occlusion_rel_margin")
        if not isinstance(self.pose_convention, str) or self.pose_convention not in ("ego_to_world", "world_to_ego"):
            raise DistanceDensityError("pose_convention must be 'ego_to_world' or 'world_to_ego'")


_BYTES_PER_POINT = 3 * 8 + 8 + 8 + 8  # xyz, confidence, priority, frame id
_BYTES_PER_OBS = 3 * 8


@dataclass
class _Frame:
    frame_id: int
    timestamp: float
    ego_to_world: np.ndarray
    world: np.ndarray
    conf: np.ndarray
    prio: np.ndarray
    cams: list[str] | None
    obs_ego: np.ndarray  # every observed point of this frame, in this frame's ego coordinates


@dataclass
class AccumulatedCloud:
    points: np.ndarray
    cameras: list[str] | None
    confidence: np.ndarray
    support: np.ndarray
    age_s: np.ndarray
    frame_ids: np.ndarray
    ranges_m: np.ndarray

    def __len__(self) -> int:
        return int(self.points.shape[0])


class FarFieldAccumulator:
    """Ego-pose-compensated rolling buffer of mid/far geometry stored in the world frame."""

    def __init__(self, config: AccumulatorConfig | None = None, **overrides: Any) -> None:
        if config is not None and overrides:
            raise DistanceDensityError("pass either config or keyword overrides, not both")
        if config is None:
            try:
                config = AccumulatorConfig(**overrides)
            except TypeError as exc:
                raise DistanceDensityError(f"unknown accumulator option: {exc}") from exc
        if not isinstance(config, AccumulatorConfig):
            raise DistanceDensityError(f"config must be an AccumulatorConfig, got {type(config).__name__}")
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._frames: list[_Frame] = []
        self._last_ts: float | None = None
        self._next_id = 0
        self._ingested = 0
        self._evicted_ttl = 0
        self._evicted_cap = 0

    # ---------------------------------------------------------- helpers
    def _pose_to_e2w(self, pose: Any, pose_convention: str | None) -> np.ndarray:
        conv = self.config.pose_convention if pose_convention is None else pose_convention
        if not isinstance(conv, str) or conv not in ("ego_to_world", "world_to_ego"):
            raise DistanceDensityError("pose_convention must be 'ego_to_world' or 'world_to_ego'")
        t = validate_se3(pose)
        return t if conv == "ego_to_world" else invert_se3(t)

    def _point_limit(self) -> int:
        cfg = self.config
        return max(0, min(int(cfg.max_buffer_points), int(cfg.max_memory_bytes) // _BYTES_PER_POINT))

    def _memory_bytes(self) -> int:
        total = 0
        for f in self._frames:
            total += int(f.world.shape[0]) * _BYTES_PER_POINT + int(f.obs_ego.shape[0]) * _BYTES_PER_OBS
        return total

    # ---------------------------------------------------------- ingest
    def ingest(self, points: Any, pose: Any, timestamp: Any, cameras: Any = None,
               confidence: Any = None, pose_convention: str | None = None) -> dict[str, Any]:
        cfg = self.config
        pts = _points_array(points)
        n = int(pts.shape[0])
        cams = _camera_list(cameras, n)
        conf = _confidence_array(confidence, n)
        e2w = self._pose_to_e2w(pose, pose_convention)
        ts = _real(timestamp, "timestamp")
        if self._last_ts is not None and ts < self._last_ts:
            raise DistanceDensityError(f"timestamp {ts!r} is older than previous {self._last_ts!r}")

        r = _ranges(pts)
        sel = np.flatnonzero(r >= float(cfg.accum_min_dist_m))
        world = _apply_se3(e2w, pts[sel])
        obs = pts.copy()
        obs_limit = max(1, int(cfg.max_memory_bytes) // (2 * _BYTES_PER_OBS))
        if obs.shape[0] > obs_limit:
            step = int(math.ceil(obs.shape[0] / obs_limit))
            obs = obs[::step].copy()
        frame = _Frame(
            frame_id=self._next_id,
            timestamp=ts,
            ego_to_world=e2w,
            world=world,
            conf=conf[sel].copy(),
            prio=_priority_vector(cams, n, None)[sel].copy(),
            cams=None if cams is None else [cams[i] for i in sel.tolist()],
            obs_ego=obs,
        )
        self._frames.append(frame)
        self._next_id += 1
        self._last_ts = ts
        self._ingested += 1
        self._evict_ttl(ts)
        self._enforce_caps()
        return self.stats()

    def _evict_ttl(self, now: float) -> None:
        cfg = self.config
        frames = self._frames
        nf = len(frames)
        keep = []
        for i, f in enumerate(frames):
            too_many = cfg.max_frames is not None and (nf - i) > int(cfg.max_frames)
            with np.errstate(over="ignore"):
                age = now - f.timestamp
            too_old = cfg.max_age_s is not None and age > float(cfg.max_age_s)
            if too_many or too_old:
                self._evicted_ttl += 1
            else:
                keep.append(f)
        self._frames = keep

    @staticmethod
    def _trim_frame(f: _Frame, limit: int) -> None:
        m = int(f.world.shape[0])
        if m <= limit:
            return
        order = np.lexsort((np.arange(m), -f.conf, -f.prio))
        keep = np.sort(order[:limit])
        f.world = f.world[keep]
        f.conf = f.conf[keep]
        f.prio = f.prio[keep]
        if f.cams is not None:
            f.cams = [f.cams[i] for i in keep.tolist()]

    def _enforce_caps(self) -> None:
        cfg = self.config
        while len(self._frames) > 1 and (
            sum(int(f.world.shape[0]) for f in self._frames) > int(cfg.max_buffer_points)
            or self._memory_bytes() > int(cfg.max_memory_bytes)
        ):
            self._frames.pop(0)
            self._evicted_cap += 1
        if self._frames:
            f = self._frames[-1]
            obs_bytes = int(f.obs_ego.shape[0]) * _BYTES_PER_OBS
            limit = min(int(cfg.max_buffer_points),
                        max(0, (int(cfg.max_memory_bytes) - obs_bytes) // _BYTES_PER_POINT))
            self._trim_frame(f, limit)
            # observations are only an aid; drop them if memory is still exceeded
            if self._memory_bytes() > int(cfg.max_memory_bytes):
                f.obs_ego = f.obs_ego[: max(0, (int(cfg.max_memory_bytes) - int(f.world.shape[0]) * _BYTES_PER_POINT) // _BYTES_PER_OBS)]

    # ---------------------------------------------------------- support / free space
    def _support(self, frames: list[_Frame]) -> list[np.ndarray]:
        vs = float(self.config.support_voxel_m)
        vox_l, fid_l = [], []
        for f in frames:
            m = int(f.world.shape[0])
            if m:
                vox_l.append(np.stack([_bin(f.world[:, k], vs, "support voxel") for k in range(3)], axis=1))
            else:
                vox_l.append(np.zeros((0, 3), dtype=np.int64))
            fid_l.append(np.full(m, f.frame_id, dtype=np.int64))
        vox = np.concatenate(vox_l) if vox_l else np.zeros((0, 3), dtype=np.int64)
        fid = np.concatenate(fid_l) if fid_l else np.zeros(0, dtype=np.int64)
        if vox.shape[0] == 0:
            support = np.zeros(0, dtype=np.int64)
        else:
            vid = _group_ids([vox[:, 0], vox[:, 1], vox[:, 2]])
            pairs = np.unique(np.stack([vid, fid], axis=1), axis=0)
            cnt = np.bincount(pairs[:, 0], minlength=int(vid.max()) + 1)
            support = cnt[vid].astype(np.int64)
        out, off = [], 0
        for f in frames:
            m = int(f.world.shape[0])
            out.append(support[off: off + m])
            off += m
        return out

    def _seen_through(self, ref: _Frame, world_pts: np.ndarray) -> np.ndarray:
        """True where the reference frame observed something beyond the point along its ray."""
        cfg = self.config
        m = int(world_pts.shape[0])
        if m == 0 or ref.obs_ego.shape[0] == 0:
            return np.zeros(m, dtype=bool)
        w2e = invert_se3(ref.ego_to_world)
        p = _apply_se3(w2e, world_pts)
        o = ref.obs_ego
        rp = _ranges(p)
        ro = _ranges(o)
        cell = float(cfg.occlusion_cell_deg)
        az_p, el_p = _angles_deg(p)
        az_o, el_o = _angles_deg(o)
        kp = np.stack([_bin(az_p, cell, "occlusion cell"), _bin(el_p, cell, "occlusion cell")], axis=1)
        ko = np.stack([_bin(az_o, cell, "occlusion cell"), _bin(el_o, cell, "occlusion cell")], axis=1)
        # nearest observation per angular cell: the first surface the ray meets.
        # If even that is beyond the old point, the ray passed through its location.
        order = np.lexsort((ro, ko[:, 1], ko[:, 0]))
        ks, rs = ko[order], ro[order]
        first = np.ones(ks.shape[0], dtype=bool)
        first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        ku, ru = ks[first], rs[first]
        allk = np.concatenate([ku, kp])
        _, inv = np.unique(allk, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        far_obs = np.full(int(inv.max()) + 1, -np.inf)
        far_obs[inv[: ku.shape[0]]] = ru
        obs_far = far_obs[inv[ku.shape[0]:]]
        with np.errstate(over="ignore", invalid="ignore"):
            margin = float(cfg.occlusion_margin_m) + float(cfg.occlusion_rel_margin) * rp
            return obs_far > rp + margin

    # ---------------------------------------------------------- query
    def query_ego(self, pose: Any = None, timestamp: Any = None,
                  pose_convention: str | None = None) -> AccumulatedCloud:
        cfg = self.config
        e2w_q = None if pose is None else self._pose_to_e2w(pose, pose_convention)
        ts_q = None if timestamp is None else _real(timestamp, "timestamp")
        if not self._frames:
            e = np.zeros(0)
            return AccumulatedCloud(np.zeros((0, 3)), None, e, np.zeros(0, np.int64), e.copy(),
                                    np.zeros(0, np.int64), e.copy())
        ref = self._frames[-1]
        if ts_q is not None and ts_q < ref.timestamp:
            raise DistanceDensityError("query timestamp is older than the latest ingested frame")
        e2w = ref.ego_to_world if e2w_q is None else e2w_q
        now = ref.timestamp if ts_q is None else ts_q

        frames = list(self._frames)
        if ts_q is not None:
            nf = len(frames)
            kept_f = []
            for i, f in enumerate(frames):
                with np.errstate(over="ignore"):
                    age = now - f.timestamp
                if cfg.max_age_s is not None and age > float(cfg.max_age_s):
                    continue
                if cfg.max_frames is not None and (nf - i) > int(cfg.max_frames):
                    continue
                kept_f.append(f)
            frames = kept_f

        support_pf = self._support(frames)
        newest_id = ref.frame_id
        has_cams = bool(frames) and all(f.cams is not None for f in frames)
        cols: dict[str, list] = {k: [] for k in ("w", "c", "p", "s", "f")}
        cams_out: list[str] = []
        for f, sup in zip(frames, support_pf):
            m = int(f.world.shape[0])
            keep = np.ones(m, dtype=bool)
            if cfg.dynamic_pruning and f.frame_id != newest_id and m:
                low = sup < int(cfg.min_support_frames)
                if cfg.drop_unconfirmed:
                    keep &= ~low
                else:
                    keep &= ~(low & self._seen_through(ref, f.world))
            idx = np.flatnonzero(keep)
            cols["w"].append(f.world[idx])
            cols["c"].append(f.conf[idx])
            cols["p"].append(f.prio[idx])
            cols["s"].append(sup[idx])
            cols["f"].append(np.full(idx.size, f.frame_id, dtype=np.int64))
            if has_cams:
                cams_out.extend(f.cams[i] for i in idx.tolist())
        world = np.concatenate(cols["w"]) if cols["w"] else np.zeros((0, 3))
        conf = np.concatenate(cols["c"]) if cols["c"] else np.zeros(0)
        prio = np.concatenate(cols["p"]) if cols["p"] else np.zeros(0)
        sup = np.concatenate(cols["s"]) if cols["s"] else np.zeros(0, np.int64)
        fid = np.concatenate(cols["f"]) if cols["f"] else np.zeros(0, np.int64)

        limit = self._point_limit()
        if world.shape[0] > limit:
            # keep newest frames first, then higher support, then higher priority
            order = np.lexsort((np.arange(world.shape[0]), -prio, -sup, -fid))
            sel = np.sort(order[:limit])
            if has_cams:
                cams_out = [cams_out[i] for i in sel.tolist()]
            world, conf, sup, fid = world[sel], conf[sel], sup[sel], fid[sel]

        ego = _apply_se3(invert_se3(e2w), world)
        ts_of = {f.frame_id: f.timestamp for f in frames}
        if fid.size:
            with np.errstate(over="ignore"):
                age = now - np.array([ts_of[int(i)] for i in fid.tolist()], dtype=np.float64)
        else:
            age = np.zeros(0)
        return AccumulatedCloud(
            points=ego,
            cameras=cams_out if has_cams else None,
            confidence=conf.copy(),
            support=sup.astype(np.int64),
            age_s=np.asarray(age, dtype=np.float64),
            frame_ids=fid.astype(np.int64),
            ranges_m=_ranges(ego),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "frames": len(self._frames),
            "buffered_points": int(sum(int(f.world.shape[0]) for f in self._frames)),
            "memory_bytes": int(self._memory_bytes()),
            "ingested_frames": int(self._ingested),
            "evicted_frames_ttl": int(self._evicted_ttl),
            "evicted_frames_cap": int(self._evicted_cap),
            "oldest_timestamp": None if not self._frames else float(self._frames[0].timestamp),
            "latest_timestamp": None if self._last_ts is None else float(self._last_ts),
            "max_buffer_points": int(self.config.max_buffer_points),
            "max_memory_bytes": int(self.config.max_memory_bytes),
        }


# ------------------------------------------------------------------ metrics


def compute_density_metrics(
    points: Any,
    cameras: Any = None,
    bands: Sequence[BandSpec] | None = None,
    bev_cell_m: float = 1.0,
    voxel_m: float = 1.0,
    angular_cell_deg: float = 1.0,
    narrow_cameras: Sequence[str] = ("narrow", "front_narrow"),
    far_min_m: float | None = None,
) -> dict[str, Any]:
    """Density-uniformity diagnostics per range band (JSON-serialisable, finite).

    Per band: count, occupied BEV area and pts/m^2, occupied voxel volume and
    pts/m^3, occupied angular cells and pts/deg^2, narrow-camera share.
    Global: far_to_near_density_ratio (angular density of last / first band),
    band_density_cv and max_to_min_band_ratio over the band angular densities,
    far_count / far_narrow_share for range >= far_min_m (default last band start).
    Empty bands have density 0; ratios with a zero denominator are 0.
    """
    pts = _points_array(points)
    n = int(pts.shape[0])
    cams = _camera_list(cameras, n)
    bl = _check_bands(DEFAULT_BANDS if bands is None else bands)
    bev = _positive(bev_cell_m, "bev_cell_m")
    vox = _positive(voxel_m, "voxel_m")
    ang = _positive(angular_cell_deg, "angular_cell_deg")
    if ang > 180.0:
        raise DistanceDensityError("angular_cell_deg must be <= 180")
    narrow = set(_name_seq(narrow_cameras, "narrow_cameras"))
    far_lo = float(bl[-1].min_m) if far_min_m is None else _non_negative(far_min_m, "far_min_m")

    r = _ranges(pts)
    band = _band_index(r, bl)
    az, el = _angles_deg(pts)
    is_narrow = _is_narrow(cams, n, tuple(narrow))
    out_bands: dict[str, Any] = {}
    dens: list[float] = []
    for bi, b in enumerate(bl):
        m = band == bi
        cnt = int(np.count_nonzero(m))
        if cnt:
            bev_cells = int(np.unique(np.stack([_bin(pts[m, 0], bev, "bev cell"), _bin(pts[m, 1], bev, "bev cell")], 1), axis=0).shape[0])
            vox_cells = int(np.unique(np.stack([_bin(pts[m, k], vox, "voxel") for k in range(3)], 1), axis=0).shape[0])
            ang_cells = int(np.unique(np.stack([_bin(az[m], ang, "angular cell"), _bin(el[m], ang, "angular cell")], 1), axis=0).shape[0])
        else:
            bev_cells = vox_cells = ang_cells = 0
        bev_area = bev_cells * bev * bev
        vol = vox_cells * vox ** 3
        solid = ang_cells * ang * ang
        d_ang = cnt / solid if solid > 0 else 0.0
        dens.append(d_ang)
        out_bands[b.name] = {
            "count": cnt,
            "bev_occupied_m2": float(bev_area),
            "bev_density_per_m2": float(cnt / bev_area) if bev_area > 0 else 0.0,
            "occupied_m3": float(vol),
            "density_per_m3": float(cnt / vol) if vol > 0 else 0.0,
            "angular_cells": ang_cells,
            "angular_density_per_deg2": float(d_ang),
            "narrow_share": float(np.count_nonzero(is_narrow[m]) / cnt) if (cams is not None and cnt) else 0.0,
        }
    ratio = dens[-1] / dens[0] if dens[0] > 0 else 0.0
    arr = np.array(dens, dtype=np.float64)
    mean = float(arr.mean())
    cv = float(arr.std() / mean) if mean > 0 else 0.0
    nz = arr[arr > 0]
    mm = float(nz.max() / nz.min()) if nz.size else 0.0
    far_mask = r >= far_lo
    fc = int(np.count_nonzero(far_mask))
    far_narrow = float(np.count_nonzero(is_narrow[far_mask]) / fc) if (cams is not None and fc) else 0.0
    res = {
        "total_count": n,
        "bands": out_bands,
        "far_min_m": float(far_lo),
        "far_count": fc,
        "far_narrow_share": far_narrow,
        "far_to_near_density_ratio": float(ratio),
        "band_density_cv": cv,
        "max_to_min_band_ratio": mm,
    }
    json.dumps(res, allow_nan=False)
    return res


# ------------------------------------------------------------------ real-clip helpers


def read_png_gray(path: Any) -> np.ndarray:
    """Stdlib PNG reader: non-interlaced grayscale 8- or 16-bit -> uint8 / uint16 array."""
    import struct
    import zlib

    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise DistanceDensityError(f"{path}: not a PNG")
    pos = 8
    idat = bytearray()
    w = h = bd = ct = inter = None
    while pos + 8 <= len(data):
        ln, typ = struct.unpack(">I4s", data[pos: pos + 8])
        chunk = data[pos + 8: pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _cm, _fm, inter = struct.unpack(">IIBBBBB", chunk)
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    if w is None or inter != 0 or ct != 0 or bd not in (8, 16):
        raise DistanceDensityError(f"{path}: unsupported PNG (need non-interlaced grayscale 8/16-bit)")
    raw = zlib.decompress(bytes(idat))
    bpp = bd // 8
    stride = w * bpp
    if len(raw) < h * (stride + 1):
        raise DistanceDensityError(f"{path}: truncated PNG data")
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int64)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1: p + 1 + stride], dtype=np.uint8).astype(np.int64)
        p += 1 + stride
        if ft == 0:
            cur = line.copy()
        elif ft == 2:
            cur = (line + prev) & 255
        elif ft in (1, 3, 4):
            cur = np.zeros(stride, dtype=np.int64)
            for i in range(stride):
                a = int(cur[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                x = int(line[i])
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) >> 1
                else:
                    pp = a + b - c
                    pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (x + pr) & 255
        else:
            raise DistanceDensityError(f"{path}: bad PNG filter {ft}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    if bd == 16:
        return ((out[:, 0::2].astype(np.uint16) << 8) | out[:, 1::2].astype(np.uint16))
    return out


def unproject_depth_to_ego(depth_cm: Any, cam: Mapping[str, Any], stride: int = 1,
                           max_range_m: float | None = None) -> np.ndarray:
    """Planar-z uint16-cm depth image -> ego-frame points (GVD camera convention).

    Invalid pixels: value 0, 65535, or depth >= 0.99 * min(far_m, 655.35)
    (sky / far-plane fills: 30005 for 300 m cameras, 10005 for 100 m cameras).
    """
    stride = _int(stride, "stride", minimum=1)
    if _is_bool(depth_cm):
        raise DistanceDensityError("depth_cm must be a 2-D numeric array")
    d = np.asarray(depth_cm)
    if d.ndim != 2 or d.dtype.kind not in "iuf":
        raise DistanceDensityError("depth_cm must be a 2-D numeric array")
    if not isinstance(cam, Mapping):
        raise DistanceDensityError("cam must be a cameras.json camera mapping")
    intr = cam.get("intrinsics")
    if not isinstance(intr, Mapping):
        raise DistanceDensityError("cam.intrinsics missing")
    fx = _positive(intr.get("fx"), "fx")
    fy = _positive(intr.get("fy"), "fy")
    cx = _real(intr.get("cx"), "cx")
    cy = _real(intr.get("cy"), "cy")
    far = _positive(cam.get("far_m"), "far_m")
    pos = _float_array(cam.get("pos_m"), "pos_m").reshape(-1)
    fwd = _float_array(cam.get("direction"), "direction").reshape(-1)
    up = _float_array(cam.get("up"), "up").reshape(-1)
    if pos.shape != (3,) or fwd.shape != (3,) or up.shape != (3,):
        raise DistanceDensityError("camera pos_m/direction/up must be length 3")
    fn = float(_safe_norm(fwd))
    if not fn > 0.0:
        raise DistanceDensityError("camera direction must be non-zero")
    fwd = fwd / fn
    right = np.cross(fwd, up)
    rn = float(_safe_norm(right))
    if not rn > 1e-9:
        raise DistanceDensityError("camera direction and up must not be parallel")
    right = right / rn
    upv = np.cross(right, fwd)
    h, w = d.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    sub = d[::stride, ::stride].astype(np.float64)
    z = sub / 100.0
    eff_far = min(far, 655.35)
    ok = np.isfinite(z) & (z > 0.0) & (z < 0.99 * eff_far) & (sub < 65535)
    us, vs, z = us[ok], vs[ok], z[ok]
    x = (us + 0.5 - cx) / fx
    y = -(vs + 0.5 - cy) / fy
    cam_pts = np.stack([x, y, np.ones_like(x)], axis=-1) * z[:, None]
    rot = np.stack([right, upv, fwd])  # rows: right, up, forward
    ego = cam_pts @ rot + pos
    if max_range_m is not None:
        mr = _positive(max_range_m, "max_range_m")
        ego = ego[_ranges(ego) <= mr]
    return ego


__all__ = [
    "RIG_CAMERAS",
    "DEFAULT_CAMERA_ANGULAR_RES",
    "DEFAULT_BANDS",
    "DistanceDensityError",
    "BandSpec",
    "DensityConfig",
    "DistanceAdaptiveSampler",
    "SampleResult",
    "sample_distance_adaptive",
    "AccumulatorConfig",
    "FarFieldAccumulator",
    "AccumulatedCloud",
    "compute_density_metrics",
    "validate_se3",
    "invert_se3",
    "ego_pose_from_state",
    "read_png_gray",
    "unproject_depth_to_ego",
]
