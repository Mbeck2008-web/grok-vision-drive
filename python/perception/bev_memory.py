"""P7 PR-1: vectorized GVD-BEVMem core and the BevMemorySnapshotV2 contract.

CPU-only, numpy-only. World-anchored 2-model IMM (CV + lane-tangent CTRV) on a
contiguous structure-of-arrays state, an O(1) 4 m spatial-hashed road-tangent
grid, range-aware polar measurement noise, 2-stage Hungarian association,
2-hit birth confirmation, duplicate NMS and Rule-3 snap-to-observation.

Out of scope here (PR-2 / PR-3): the 32-D re-ID head (callers may pass
embeddings), free-space carving, and the planner caution cap.

Units: metres, seconds, radians. Clock: sim_t seconds, non-decreasing.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

BEV_MEMORY_HORIZON_S = 15.0
MAX_TRACKS = 64
SNAPSHOT_V2_VERSION = 2
EMB_DIM = 32

STAGE1_MAX_AGE_S = 0.85
BIRTH_CONFIRM_S = 0.45
EXIST_DECAY_PER_S = 0.045
EXIST_FLOOR = 0.05
BIG_COST = 1e6

VIS_VISIBLE = 0
VIS_HIDDEN = 1
VIS_TENTATIVE = 2

_F32_MAX = float(np.finfo(np.float32).max)

_V1_FIELDS = ("t_s", "horizon_s", "track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id",
              "age_s", "visible", "confidence")
_V2_ARRAYS = {
    "track_id": ((), np.dtype(np.int64)),
    "pos_xyz": ((3,), np.dtype(np.float32)),
    "vel_xy": ((2,), np.dtype(np.float32)),
    "size_lwh": ((3,), np.dtype(np.float32)),
    "yaw_rad": ((), np.dtype(np.float32)),
    "class_id": ((), np.dtype(np.int32)),
    "age_s": ((), np.dtype(np.float32)),
    "visible": ((), np.dtype(np.bool_)),
    "confidence": ((), np.dtype(np.float32)),
    "cov_xy": ((2, 2), np.dtype(np.float32)),
    "p_exist": ((), np.dtype(np.float32)),
    "vis_state": ((), np.dtype(np.int8)),
    "mode_probs": ((2,), np.dtype(np.float32)),
}


class BevMemoryError(ValueError):
    """Invalid input or contract violation."""


def _real_scalar(v: Any, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise BevMemoryError(f"{name} must be a real number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise BevMemoryError(f"{name} must be finite, got {v!r}")
    return f


def _float_array(v: Any, shape_tail: tuple[int, ...], name: str, m: int | None = None) -> np.ndarray:
    if isinstance(v, (bool, np.bool_)):
        raise BevMemoryError(f"{name} must be numeric, got bool")
    try:
        raw = np.asarray(v)
    except Exception as exc:
        raise BevMemoryError(f"{name} is not array-like") from exc
    if raw.dtype.kind == "b":
        raise BevMemoryError(f"{name} must be numeric, got bool array")
    if raw.dtype.kind == "O":
        for x in raw.flat:
            if isinstance(x, (bool, np.bool_)):
                raise BevMemoryError(f"{name} must be numeric, got bool")
            if isinstance(x, (int, np.integer)):
                if int(x) > 2**63 - 1 or int(x) < -(2**63):
                    raise BevMemoryError(f"{name} has an integer outside int64 range")
        try:
            raw = raw.astype(np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BevMemoryError(f"{name} must be numeric") from exc
    if raw.dtype.kind not in "iuf":
        raise BevMemoryError(f"{name} must be numeric, got dtype {raw.dtype}")
    arr = raw.astype(np.float64)
    if arr.ndim != 1 + len(shape_tail) or tuple(arr.shape[1:]) != tuple(shape_tail):
        raise BevMemoryError(f"{name} has wrong shape {arr.shape}")
    if m is not None and arr.shape[0] != m:
        raise BevMemoryError(f"{name} length {arr.shape[0]} != detection count {m}")
    if not np.all(np.isfinite(arr)):
        raise BevMemoryError(f"{name} must be finite")
    if arr.size and float(np.max(np.abs(arr))) > _F32_MAX:
        raise BevMemoryError(f"{name} out of float32 range")
    return arr


def _int_array(v: Any, name: str, m: int, lo: int, hi: int) -> np.ndarray:
    raw = np.asarray(v)
    if raw.dtype.kind == "b":
        raise BevMemoryError(f"{name} must be integer, got bool array")
    if raw.ndim != 1 or raw.shape[0] != m:
        raise BevMemoryError(f"{name} must have shape (M,), got {raw.shape}")
    if raw.dtype.kind == "O":
        vals = []
        for x in raw.flat:
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise BevMemoryError(f"{name} must be integer, got {x!r}")
            vals.append(int(x))
        for x in vals:
            if x < lo or x > hi:
                raise BevMemoryError(f"{name} out of range [{lo}, {hi}]")
        return np.array(vals, dtype=np.int64)
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)) or not np.all(raw == np.round(raw)):
            raise BevMemoryError(f"{name} must be integral")
        if raw.size and (np.max(np.abs(raw)) > 2**53):
            raise BevMemoryError(f"{name} out of exact integer range")
        raw = raw.astype(np.int64)
    elif raw.dtype.kind == "u":
        if raw.size and int(raw.max()) > 2**53:
            raise BevMemoryError(f"{name} out of exact integer range")
        raw = raw.astype(np.int64)
    elif raw.dtype.kind != "i":
        raise BevMemoryError(f"{name} must be integer, got dtype {raw.dtype}")
    out = raw.astype(np.int64)
    if out.size and (int(out.min()) < lo or int(out.max()) > hi):
        raise BevMemoryError(f"{name} out of range [{lo}, {hi}]")
    return out


def range_aware_R_xy(pos_xy: np.ndarray, ego_xy: np.ndarray) -> np.ndarray:
    """Range-aware polar measurement covariance in world XY, shape (M, 2, 2).

    sigma_r = 0.028 r + 0.25 m, sigma_t = 0.22 m, rotated by bearing from ego.
    """
    pos = np.asarray(pos_xy, dtype=np.float64).reshape(-1, 2)
    dv = pos - np.asarray(ego_xy, dtype=np.float64).reshape(-1)[:2][None, :]
    dist = np.hypot(dv[:, 0], dv[:, 1])
    safe = np.maximum(dist, 1e-6)
    rx = np.where(dist > 1e-6, dv[:, 0] / safe, 1.0)
    ry = np.where(dist > 1e-6, dv[:, 1] / safe, 0.0)
    sr2 = (0.028 * dist + 0.25) ** 2
    st2 = 0.22**2
    R = np.empty((pos.shape[0], 2, 2), dtype=np.float64)
    R[:, 0, 0] = sr2 * rx * rx + st2 * ry * ry
    R[:, 1, 1] = sr2 * ry * ry + st2 * rx * rx
    R[:, 0, 1] = (sr2 - st2) * rx * ry
    R[:, 1, 0] = R[:, 0, 1]
    return R


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost assignment (Hungarian, shortest augmenting path).

    Returns (row_idx, col_idx) with min(n_rows, n_cols) pairs, rows ascending.
    """
    C = np.asarray(cost, dtype=np.float64)
    if C.ndim != 2:
        raise BevMemoryError("cost must be 2-D")
    n, m = C.shape
    if n == 0 or m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    transposed = n > m
    if transposed:
        C = C.T
        n, m = m, n
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row = C[i0 - 1]
            ui0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows = []
    cols = []
    for j in range(1, m + 1):
        if p[j] != 0:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    r = np.array(rows, dtype=np.int64)
    c = np.array(cols, dtype=np.int64)
    if transposed:
        r, c = c, r
    order = np.argsort(r, kind="stable")
    return r[order], c[order]


class FastRoadTangentGrid:
    """O(1) 4 m spatial-hashed world BEV road-tangent and curvature field (zero GT, zero HD map)."""

    def __init__(self, cell_m: float = 4.0, max_cells: int = 2048, history_s: float = 60.0) -> None:
        self.cell_m = float(cell_m)
        self.max_cells = int(max_cells)
        self.history_s = float(history_s)
        # key -> [px, py, tx, ty, curv, count, t_last, seq]
        self.cells: dict[tuple[int, int], list[float]] = {}
        # src id -> last (px, py, tx, ty, has_t). LRU-ordered; entries of dead tracks are dropped by
        # retain() after each update, and the size cap bounds direct users of the grid.
        self._last: dict[int, tuple[float, float, float, float, bool]] = {}
        self._last_cap = 4 * int(max_cells)
        self._seq = 0
        self._dirty = True
        self._keys = np.zeros(0, dtype=np.uint64)
        self._vals = np.zeros((0, 7), dtype=np.float64)
        self._prune_t: float | None = None
        self._t_max = -math.inf

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    def _prune(self, t: float) -> None:
        # Cells expire history_s after their last update; sweeping every call is O(cells),
        # so sweep at most once per second of clock (expiry lag <= 1 s, bounded memory).
        self._t_max = max(self._t_max, t)
        if self._prune_t is not None and self._t_max - self._prune_t < 1.0:
            return
        self._prune_t = self._t_max
        old = [k for k, c in self.cells.items() if self._t_max - c[6] > self.history_s]
        for k in old:
            del self.cells[k]
        if old:
            self._dirty = True

    def add_observation(self, src_id: int, px: float, py: float, t: float) -> None:
        px = float(px)
        py = float(py)
        t = float(t)
        self._prune(t)
        prev = self._last.get(src_id)
        if prev is None:
            self._touch_last(src_id, (px, py, 0.0, 0.0, False))
            return
        x0, y0, tx0, ty0, has_t = prev
        dx, dy = px - x0, py - y0
        ds = math.hypot(dx, dy)
        if ds < 1.8:
            self._touch_last(src_id, prev)
            return
        if ds > 60.0:
            self._touch_last(src_id, (px, py, 0.0, 0.0, False))
            return
        tx, ty = dx / ds, dy / ds
        curv = 0.0
        if has_t:
            cross = tx0 * ty - ty0 * tx
            dot = max(-1.0, min(1.0, tx0 * tx + ty0 * ty))
            curv = max(-0.10, min(0.10, math.atan2(cross, dot) / max(ds, 1.0)))
        self._touch_last(src_id, (px, py, tx, ty, True))
        key = (int(math.floor(px / self.cell_m)), int(math.floor(py / self.cell_m)))
        c = self.cells.get(key)
        self._seq += 1
        if c is None:
            if len(self.cells) >= self.max_cells:
                oldest = min(self.cells, key=lambda k: self.cells[k][7])
                del self.cells[oldest]
            self.cells[key] = [px, py, tx, ty, curv, 1.0, t, float(self._seq)]
        else:
            c[6] = t
            c[7] = float(self._seq)
            if c[2] * tx + c[3] * ty >= 0.0:
                a = 0.25
                c[0] = (1 - a) * c[0] + a * px
                c[1] = (1 - a) * c[1] + a * py
                ntx = (1 - a) * c[2] + a * tx
                nty = (1 - a) * c[3] + a * ty
                nrm = math.hypot(ntx, nty) + 1e-12
                c[2], c[3] = ntx / nrm, nty / nrm
                c[4] = (1 - a) * c[4] + a * curv
                c[5] += 1.0
        self._dirty = True

    def _touch_last(self, src_id: int, val: tuple[float, float, float, float, bool]) -> None:
        self._last.pop(src_id, None)
        self._last[src_id] = val  # dicts keep insertion order, so the first key is the least recent
        while len(self._last) > self._last_cap:
            del self._last[next(iter(self._last))]

    def retain(self, live_ids: Any) -> None:
        """Drop per-source history for sources that no longer exist (dead tracks)."""
        live = {int(i) for i in live_ids}
        for k in [k for k in self._last if k not in live]:
            del self._last[k]

    def _rebuild(self) -> None:
        n = len(self.cells)
        keys = np.empty(n, dtype=np.uint64)
        vals = np.empty((n, 7), dtype=np.float64)
        for i, ((ix, iy), c) in enumerate(self.cells.items()):
            keys[i] = np.uint64(((ix + (1 << 31)) % (1 << 32)) * (1 << 32) + ((iy + (1 << 31)) % (1 << 32)))
            vals[i] = c[:7]
        order = np.argsort(keys, kind="stable")
        self._keys = keys[order]
        self._vals = vals[order]
        self._dirty = False

    def query(self, pos_xy: np.ndarray, heading: np.ndarray, t_unused: np.ndarray | None = None,
              max_dist: float = 9.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 3x3-neighbourhood lookup for N queries.

        Returns (ok (N,), tangent (N, 2) oriented with heading, curvature (N,), lateral offset (N,)).
        """
        if self._dirty:
            self._rebuild()
        pos = np.asarray(pos_xy, dtype=np.float64).reshape(-1, 2)
        hd = np.asarray(heading, dtype=np.float64).reshape(-1, 2)
        n = pos.shape[0]
        best_s = np.full(n, np.inf)
        best = np.full(n, -1, dtype=np.int64)
        best_sign = np.ones(n)
        if self._keys.shape[0] and n:
            ix = np.floor(pos[:, 0] / self.cell_m).astype(np.int64)
            iy = np.floor(pos[:, 1] / self.cell_m).astype(np.int64)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    key = (((ix + dx + (1 << 31)) & 0xFFFFFFFF).astype(np.uint64) * np.uint64(1 << 32)
                           + ((iy + dy + (1 << 31)) & 0xFFFFFFFF).astype(np.uint64))
                    idx = np.searchsorted(self._keys, key)
                    idx_c = np.minimum(idx, self._keys.shape[0] - 1)
                    found = self._keys[idx_c] == key
                    cv = self._vals[idx_c]
                    dot = cv[:, 2] * hd[:, 0] + cv[:, 3] * hd[:, 1]
                    d2 = (cv[:, 0] - pos[:, 0]) ** 2 + (cv[:, 1] - pos[:, 1]) ** 2
                    ok = found & (np.abs(dot) > 0.65) & (d2 <= max_dist * max_dist)
                    sc = np.where(ok, d2 + np.where(dot > 0, 0.0, 12.0), np.inf)
                    better = sc < best_s
                    best_s = np.where(better, sc, best_s)
                    best = np.where(better, idx_c, best)
                    best_sign = np.where(better, np.where(dot >= 0, 1.0, -1.0), best_sign)
        ok = np.isfinite(best_s)
        bi = np.maximum(best, 0)
        cv = self._vals[bi] if self._vals.shape[0] else np.zeros((max(n, 1), 7))
        if cv.shape[0] < n:
            cv = np.zeros((n, 7))
        tan = np.stack([cv[:, 2] * best_sign, cv[:, 3] * best_sign], axis=1)
        curv = cv[:, 4] * best_sign
        lat = (pos[:, 0] - cv[:, 0]) * (-tan[:, 1]) + (pos[:, 1] - cv[:, 1]) * tan[:, 0]
        tan = np.where(ok[:, None], tan, hd)
        return ok, tan, np.where(ok, curv, 0.0), np.where(ok, lat, 0.0)


def _json_default_reject(c: str) -> Any:
    raise BevMemoryError(f"non-finite JSON constant {c}")


@dataclass(frozen=True)
class BevMemorySnapshotV2:
    """Deterministic snapshot of the 15 s BEV object memory (schema version 2).

    V1 fields (BevMemorySnapshot) keep their names, shapes and dtypes; V2 adds
    cov_xy (M,2,2) float32 m^2, p_exist (M,) float32, vis_state (M,) int8
    (0 visible, 1 hidden, 2 tentative) and mode_probs (M,2) float32 [CV, lane].
    """

    t_s: float
    horizon_s: float
    track_id: np.ndarray
    pos_xyz: np.ndarray
    vel_xy: np.ndarray
    size_lwh: np.ndarray
    yaw_rad: np.ndarray
    class_id: np.ndarray
    age_s: np.ndarray
    visible: np.ndarray
    confidence: np.ndarray
    cov_xy: np.ndarray
    p_exist: np.ndarray
    vis_state: np.ndarray
    mode_probs: np.ndarray
    schema_version: int = SNAPSHOT_V2_VERSION

    def __len__(self) -> int:
        return int(self.track_id.shape[0])

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"schema_version": int(self.schema_version), "t_s": float(self.t_s),
                             "horizon_s": float(self.horizon_s)}
        for name in _V2_ARRAYS:
            arr = getattr(self, name)
            d[name] = arr.tolist()
        return d

    def to_v1_dict(self) -> dict[str, Any]:
        d = self.to_dict()
        return {k: d[k] for k in _V1_FIELDS}

    def to_json(self) -> str:
        try:
            return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise BevMemoryError(f"snapshot is not strict JSON: {exc}") from exc

    @classmethod
    def from_json(cls, text: str) -> "BevMemorySnapshotV2":
        try:
            d = json.loads(text, parse_constant=_json_default_reject)
        except BevMemoryError:
            raise
        except (TypeError, ValueError) as exc:
            raise BevMemoryError(f"invalid snapshot JSON: {exc}") from exc
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BevMemorySnapshotV2":
        if not isinstance(d, Mapping):
            raise BevMemoryError("snapshot must be a mapping")
        ver = d.get("schema_version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver != SNAPSHOT_V2_VERSION:
            raise BevMemoryError(f"unsupported schema_version {ver!r}, expected {SNAPSHOT_V2_VERSION}")
        t_s = _real_scalar(d.get("t_s"), "t_s")
        horizon = _real_scalar(d.get("horizon_s"), "horizon_s")
        if "track_id" not in d or not isinstance(d["track_id"], (list, tuple)):
            raise BevMemoryError("track_id must be a list")
        m = len(d["track_id"])
        arrays: dict[str, np.ndarray] = {}
        for name, (tail, dt) in _V2_ARRAYS.items():
            if name not in d:
                raise BevMemoryError(f"missing {name}")
            v = d[name]
            if name == "visible":
                if not isinstance(v, (list, tuple)) or len(v) != m or not all(isinstance(x, bool) for x in v):
                    raise BevMemoryError("visible must be a list of bool")
                arrays[name] = np.array(v, dtype=np.bool_)
                continue
            if dt.kind in "iu":
                arrays[name] = _int_array(v, name, m, int(np.iinfo(dt).min), int(np.iinfo(dt).max)).astype(dt)
                continue
            if not isinstance(v, (list, tuple)) or len(v) != m:
                raise BevMemoryError(f"{name} must be a list of length {m}")
            if tail == ():
                arr = _float_array(list(v), (), name, m)
            elif m == 0:
                arr = np.zeros((0,) + tail)
            else:
                stacked = np.empty((m,) + tail, dtype=object)
                for i, x in enumerate(v):
                    xa = np.asarray(x, dtype=object)
                    if xa.shape != tail:
                        raise BevMemoryError(f"{name}[{i}] must have shape {tail}")
                    stacked[i] = xa
                arr = _float_array(stacked, tail, name, m)
            with np.errstate(over="ignore"):
                f32 = arr.astype(np.float32)
            if not np.all(np.isfinite(f32)):
                raise BevMemoryError(f"{name} out of float32 range")
            arrays[name] = f32
        if m and np.any(np.diff(arrays["track_id"]) <= 0):
            raise BevMemoryError("track_id must be strictly increasing")
        if np.any(arrays["age_s"] < 0):
            raise BevMemoryError("age_s must be >= 0")
        if np.any((arrays["p_exist"] < 0) | (arrays["p_exist"] > 1)):
            raise BevMemoryError("p_exist must be in [0, 1]")
        if np.any((arrays["confidence"] < 0) | (arrays["confidence"] > 1)):
            raise BevMemoryError("confidence must be in [0, 1]")
        if np.any((arrays["vis_state"] < 0) | (arrays["vis_state"] > 2)):
            raise BevMemoryError("vis_state must be 0, 1 or 2")
        mp = arrays["mode_probs"]
        if m and (np.any(mp < -1e-6) or not np.allclose(mp.sum(axis=1), 1.0, atol=1e-4)):
            raise BevMemoryError("mode_probs rows must be probabilities summing to 1")
        cov = arrays["cov_xy"]
        if m and not np.allclose(cov[:, 0, 1], cov[:, 1, 0], atol=1e-5):
            raise BevMemoryError("cov_xy must be symmetric")
        return cls(t_s=t_s, horizon_s=horizon, schema_version=SNAPSHOT_V2_VERSION, **arrays)


def _nonfinite_snapshot_field(s: BevMemorySnapshotV2) -> str | None:
    for name in ("pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "age_s", "cov_xy", "p_exist", "mode_probs"):
        if not np.all(np.isfinite(getattr(s, name))):
            return name
    if not (math.isfinite(s.t_s) and math.isfinite(s.horizon_s)):
        return "t_s"
    return None


def _copy_snapshot(s: BevMemorySnapshotV2) -> BevMemorySnapshotV2:
    arrays = {name: getattr(s, name).copy() for name in _V2_ARRAYS}
    return BevMemorySnapshotV2(t_s=s.t_s, horizon_s=s.horizon_s, schema_version=s.schema_version, **arrays)


class GvdBevMem:
    """Vectorized world-anchored 15 s BEV memory of seen-then-hidden dynamic agents."""

    _FIELDS = ("id", "X", "P", "lwh", "yaw", "cls", "emb", "has_emb", "z", "last_seen", "p_exist",
               "visible", "hits", "mode_probs", "lat_off", "has_lat", "lane_locked", "lane_tan", "lane_curv")

    def __init__(self, horizon_s: float = BEV_MEMORY_HORIZON_S, max_tracks: int = MAX_TRACKS) -> None:
        h = _real_scalar(horizon_s, "horizon_s")
        if h <= 0.0:
            raise BevMemoryError(f"horizon_s must be positive, got {horizon_s!r}")
        if isinstance(max_tracks, (bool, np.bool_)) or not isinstance(max_tracks, (int, np.integer)):
            raise BevMemoryError(f"max_tracks must be an int, got {max_tracks!r}")
        if not (1 <= int(max_tracks) <= MAX_TRACKS):
            raise BevMemoryError(f"max_tracks must be in [1, {MAX_TRACKS}], got {max_tracks!r}")
        self.horizon_s = h
        self.max_tracks = int(max_tracks)
        self.road_grid = FastRoadTangentGrid()
        self._next_id = 1
        self._last_t: float | None = None
        self._n = 0
        self.id = np.zeros(0, dtype=np.int64)
        self.X = np.zeros((0, 4))
        self.P = np.zeros((0, 4, 4))
        self.lwh = np.zeros((0, 3))
        self.yaw = np.zeros(0)
        self.cls = np.zeros(0, dtype=np.int64)
        self.emb = np.zeros((0, EMB_DIM))
        self.has_emb = np.zeros(0, dtype=bool)
        self.z = np.zeros(0)
        self.last_seen = np.zeros(0)
        self.p_exist = np.zeros(0)
        self.visible = np.zeros(0, dtype=bool)
        self.hits = np.zeros(0, dtype=np.int64)
        self.mode_probs = np.zeros((0, 2))
        self.lat_off = np.zeros(0)
        self.has_lat = np.zeros(0, dtype=bool)
        self.lane_locked = np.zeros(0, dtype=bool)
        self.lane_tan = np.zeros((0, 2))
        self.lane_curv = np.zeros(0)
        self._map = np.zeros(0, dtype=np.int64)
        self._snap: BevMemorySnapshotV2 | None = None

    @property
    def n_tracks(self) -> int:
        return int(self._n)

    @property
    def last_t(self) -> float | None:
        return self._last_t

    def snapshot(self) -> BevMemorySnapshotV2:
        if self._snap is None:
            t = 0.0 if self._last_t is None else self._last_t
            self._snap = self._build_snapshot(t)
        return _copy_snapshot(self._snap)

    def _parse_ego(self, ego_pos: Any) -> np.ndarray:
        if isinstance(ego_pos, (bool, np.bool_)):
            raise BevMemoryError("ego_pos must be numeric, got bool")
        raw = np.asarray(ego_pos)
        if raw.dtype.kind == "b":
            raise BevMemoryError("ego_pos must be numeric, got bool")
        if raw.ndim != 1 or raw.shape[0] not in (2, 3):
            raise BevMemoryError(f"ego_pos must have shape (2,) or (3,), got {raw.shape}")
        arr = _float_array(raw.reshape(1, raw.shape[0]), (raw.shape[0],), "ego_pos")[0]
        return arr[:2].copy()

    def _parse_dets(self, dets: Any) -> dict[str, Any]:
        if dets is None:
            dets = {}
        if not isinstance(dets, Mapping):
            raise BevMemoryError("detections must be a mapping of arrays or None")
        if len(dets) == 0 or ("pos_xy" in dets and np.asarray(dets["pos_xy"]).size == 0 and len(dets) <= 1):
            return {"pos_xy": np.zeros((0, 2)), "vel_xy": np.zeros((0, 2)), "lwh": np.zeros((0, 3)),
                    "yaw_rad": np.zeros(0), "class_id": np.zeros(0, dtype=np.int64), "pos_z": np.zeros(0),
                    "emb": None, "has_vel": True}
        if "pos_xy" not in dets:
            raise BevMemoryError("detections missing pos_xy")
        pos = _float_array(dets["pos_xy"], (2,), "pos_xy")
        m = pos.shape[0]
        out: dict[str, Any] = {"pos_xy": pos}
        # A missing vel_xy is "unknown", not a measured 0 m/s: zeros are only a placeholder for
        # heading/cost code, and has_vel=False makes the update position-only.
        out["has_vel"] = "vel_xy" in dets
        out["vel_xy"] = _float_array(dets["vel_xy"], (2,), "vel_xy", m) if out["has_vel"] else np.zeros((m, 2))
        if "lwh" in dets or "size_lwh" in dets:
            lwh = _float_array(dets["lwh"] if "lwh" in dets else dets["size_lwh"], (3,), "lwh", m)
            if np.any(lwh <= 0.0):
                raise BevMemoryError("lwh must be positive")
            out["lwh"] = lwh
        else:
            out["lwh"] = np.tile(np.array([4.5, 1.9, 1.5]), (m, 1))
        out["yaw_rad"] = (_float_array(dets["yaw_rad"], (), "yaw_rad", m) if "yaw_rad" in dets
                          else np.arctan2(out["vel_xy"][:, 1], out["vel_xy"][:, 0]))
        if "class_id" in dets:
            out["class_id"] = _int_array(dets["class_id"], "class_id", m, -(2**31), 2**31 - 1)
        else:
            out["class_id"] = np.zeros(m, dtype=np.int64)
        out["pos_z"] = _float_array(dets["pos_z"], (), "pos_z", m) if "pos_z" in dets else np.zeros(m)
        if dets.get("emb") is not None:
            emb = _float_array(dets["emb"], (EMB_DIM,), "emb", m)
            nrm = np.linalg.norm(emb, axis=1)
            out["emb"] = emb / np.maximum(nrm, 1e-12)[:, None]
            out["emb_ok"] = nrm > 1e-9
        else:
            out["emb"] = None
        return out

    def update(self, t_s: Any, ego_pos: Any, detections: Any = None) -> BevMemorySnapshotV2:
        t = _real_scalar(t_s, "t_s")
        ego_xy = self._parse_ego(ego_pos)
        dets = self._parse_dets(detections)
        if self._last_t is not None and t < self._last_t:
            raise BevMemoryError(f"non-monotonic sim_t: {t} < previous {self._last_t}")
        dt = 0.0 if self._last_t is None else t - self._last_t
        backup = self._state_copy()
        prev_t = self._last_t
        self._last_t = t

        self.road_grid.add_observation(-1, float(ego_xy[0]), float(ego_xy[1]), t)
        if dt > 0.0 and self._n:
            self._predict(dt)

        n = self._n
        m = dets["pos_xy"].shape[0]
        matched_tr = np.zeros(n, dtype=bool)
        matched_det = np.zeros(m, dtype=bool)
        was_hidden = ~self.visible.copy()
        self._map = np.full(n, -1, dtype=np.int64)

        if n and m:
            age = t - self.last_seen
            cost2, valid2 = self._cost_matrix(dets, ego_xy)
            gate1 = self._stage1_gate(dets, ego_xy)
            s1 = age <= STAGE1_MAX_AGE_S
            self._assign_stage(cost2, gate1 & s1[:, None], matched_tr, matched_det)
            s2 = (age > STAGE1_MAX_AGE_S) & (age <= self.horizon_s)
            self._assign_stage(cost2, valid2 & s2[:, None], matched_tr, matched_det)

        if matched_tr.any():
            self._update_matched(matched_tr, dets, ego_xy, t, was_hidden)

        for j in np.flatnonzero(~matched_det).tolist():
            if self._n >= self.max_tracks:
                break
            self._birth(j, dets, ego_xy, t)

        self._manage_unmatched(t, dt)
        self._enforce_capacity()
        self.road_grid.retain([-1, *self.id.tolist()])
        with np.errstate(over="ignore"):
            snap = self._build_snapshot(t)
        bad = _nonfinite_snapshot_field(snap)
        if bad is not None:
            # e.g. a position ~1e21 m is inside float32 range but its range-based covariance is not.
            # Reject atomically instead of leaving a poisoned state behind.
            self._state_restore(backup)
            self._last_t = prev_t
            raise BevMemoryError(f"update produced a non-finite {bad} (input out of representable range)")
        self._snap = snap
        return _copy_snapshot(self._snap)

    def _state_copy(self) -> dict[str, Any]:
        g = self.road_grid
        return {
            "fields": {name: getattr(self, name).copy() for name in self._FIELDS},
            "n": self._n, "next_id": self._next_id, "snap": self._snap, "map": self._map.copy(),
            "cells": {k: list(c) for k, c in g.cells.items()}, "last": dict(g._last),
            "seq": g._seq, "prune_t": g._prune_t, "t_max": g._t_max,
        }

    def _state_restore(self, b: dict[str, Any]) -> None:
        for name, arr in b["fields"].items():
            setattr(self, name, arr)
        self._n = b["n"]
        self._next_id = b["next_id"]
        self._snap = b["snap"]
        self._map = b["map"]
        g = self.road_grid
        g.cells = b["cells"]
        g._last = b["last"]
        g._seq = b["seq"]
        g._dirty = True  # cached key/value arrays are rebuilt on the next query
        g._prune_t = b["prune_t"]
        g._t_max = b["t_max"]

    def _predict(self, dt: float) -> None:
        X = self.X
        dt_eff = min(dt, self.horizon_s + 1.0)
        F = np.array([[1.0, 0.0, dt_eff, 0.0], [0.0, 1.0, 0.0, dt_eff], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        X_cv = X @ F.T
        spd = np.hypot(X[:, 2], X[:, 3])
        use_vel = spd > 0.8
        hx = np.where(use_vel, X[:, 2] / np.maximum(spd, 1e-9), np.cos(self.yaw))
        hy = np.where(use_vel, X[:, 3] / np.maximum(spd, 1e-9), np.sin(self.yaw))
        ok, tan, curv, lat = self.road_grid.query(X[:, :2], np.stack([hx, hy], axis=1))
        # Beyond the mapped road (the field only holds already-driven cells) a hidden
        # lane-locked track keeps integrating its last tangent/curvature (dead reckoning).
        coast = ~ok & ~self.visible & self.has_lat & (spd > 1.0)
        tan = np.where(coast[:, None], self.lane_tan, tan)
        curv = np.where(coast, self.lane_curv, curv)
        lat = np.where(coast, self.lat_off, lat)
        lane = (ok | coast) & (spd > 1.0)
        dth = curv * spd * dt_eff
        c, s = np.cos(dth), np.sin(dth)
        ntx = c * tan[:, 0] - s * tan[:, 1]
        nty = s * tan[:, 0] + c * tan[:, 1]
        refresh = self.visible | ~self.has_lat
        lat_off = np.where(refresh & lane, np.clip(lat, -4.5, 4.5), self.lat_off)
        self.lat_off = np.where(lane, lat_off, self.lat_off)
        self.has_lat = self.has_lat | lane
        err_lat = lat - lat_off
        pull = 0.20 * err_lat * min(1.0, dt_eff * 3.0)
        px_l = X[:, 0] + ntx * spd * dt_eff + pull * nty
        py_l = X[:, 1] + nty * spd * dt_eff - pull * ntx
        w_lane = np.where(self.visible, 0.40, 0.85)
        X_new = X_cv.copy()
        X_new[:, 0] = np.where(lane, (1 - w_lane) * X_cv[:, 0] + w_lane * px_l, X_cv[:, 0])
        X_new[:, 1] = np.where(lane, (1 - w_lane) * X_cv[:, 1] + w_lane * py_l, X_cv[:, 1])
        X_new[:, 2] = np.where(lane, (1 - w_lane) * X_cv[:, 2] + w_lane * ntx * spd, X_cv[:, 2])
        X_new[:, 3] = np.where(lane, (1 - w_lane) * X_cv[:, 3] + w_lane * nty * spd, X_cv[:, 3])
        self.X = X_new
        self.mode_probs = np.stack([np.where(lane, 1 - w_lane, 1.0), np.where(lane, w_lane, 0.0)], axis=1)
        self.lane_locked = lane
        self.lane_tan = np.where(lane[:, None], np.stack([ntx, nty], axis=1), self.lane_tan)
        self.lane_curv = np.where(lane, curv, self.lane_curv)
        moving = spd > 0.8
        self.yaw = np.where(lane & moving, np.arctan2(X_new[:, 3], X_new[:, 2]), self.yaw)

        q_lon = np.where(lane, 1.55**2, 1.95**2)
        q_lat = np.where(lane, 0.60**2, 1.35**2)
        q00 = q_lon * hx * hx + q_lat * hy * hy
        q11 = q_lon * hy * hy + q_lat * hx * hx
        q01 = (q_lon - q_lat) * hx * hy
        dt2 = dt_eff * dt_eff
        dt3 = 0.5 * dt2 * dt_eff
        dt4 = 0.25 * dt2 * dt2
        P = np.einsum("ij,njk,lk->nil", F, self.P, F)
        Q = np.zeros_like(P)
        Q[:, 0, 0] = dt4 * q00 + 0.08 * dt_eff
        Q[:, 1, 1] = dt4 * q11 + 0.08 * dt_eff
        Q[:, 0, 1] = Q[:, 1, 0] = dt4 * q01
        Q[:, 0, 2] = Q[:, 2, 0] = dt3 * q00
        Q[:, 1, 3] = Q[:, 3, 1] = dt3 * q11
        Q[:, 0, 3] = Q[:, 3, 0] = Q[:, 1, 2] = Q[:, 2, 1] = dt3 * q01
        Q[:, 2, 2] = dt2 * q00
        Q[:, 3, 3] = dt2 * q11
        Q[:, 2, 3] = Q[:, 3, 2] = dt2 * q01
        d_cv = X_cv - X_new
        X_lane = np.stack([px_l, py_l, ntx * spd, nty * spd], axis=1)
        d_ln = X_lane - X_new
        spread = (self.mode_probs[:, 0, None, None] * d_cv[:, :, None] * d_cv[:, None, :]
                  + self.mode_probs[:, 1, None, None] * d_ln[:, :, None] * d_ln[:, None, :])
        spread = np.where(lane[:, None, None], spread, 0.0)
        P = P + Q + spread
        P = 0.5 * (P + np.transpose(P, (0, 2, 1)))
        Rh = np.stack([np.stack([hx, -hy], axis=1), np.stack([hy, hx], axis=1)], axis=1)
        Pl = np.einsum("nji,njk,nkl->nil", Rh, P[:, :2, :2], Rh)
        Pl[:, 0, 0] = np.minimum(Pl[:, 0, 0], 42.0**2)
        Pl[:, 1, 1] = np.minimum(Pl[:, 1, 1], np.where(lane, 6.5, 18.0) ** 2)
        P[:, :2, :2] = np.einsum("nij,njk,nlk->nil", Rh, Pl, Rh)
        self.P = P

    def _pair_terms(self, dets: Mapping[str, Any], ego_xy: np.ndarray):
        R = range_aware_R_xy(dets["pos_xy"], ego_xy)
        Ppp = self.P[:, :2, :2]
        s00 = Ppp[:, 0, 0][:, None] + R[None, :, 0, 0]
        s11 = Ppp[:, 1, 1][:, None] + R[None, :, 1, 1]
        s01 = Ppp[:, 0, 1][:, None] + R[None, :, 0, 1]
        detS = np.maximum(s00 * s11 - s01 * s01, 1e-9)
        ix = dets["pos_xy"][None, :, 0] - self.X[:, 0][:, None]
        iy = dets["pos_xy"][None, :, 1] - self.X[:, 1][:, None]
        d2 = (s11 * ix * ix - 2.0 * s01 * ix * iy + s00 * iy * iy) / detS
        eu2 = ix * ix + iy * iy
        return d2, eu2, (s00, s11, s01, ix, iy)

    def _stage1_gate(self, dets: Mapping[str, Any], ego_xy: np.ndarray) -> np.ndarray:
        d2, eu2, _ = self._pair_terms(dets, ego_xy)
        same = self.cls[:, None] == dets["class_id"][None, :]
        return same & (d2 <= 13.82) & (eu2 <= 10.0**2)

    def _cost_matrix(self, dets: Mapping[str, Any], ego_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stage-2 joint cost (N, M) and validity mask."""
        _, eu2, (s00, s11, s01, ix, iy) = self._pair_terms(dets, ego_xy)
        s00i, s11i = s00 + 1.5, s11 + 1.5
        detSi = np.maximum(s00i * s11i - s01 * s01, 1e-9)
        d2i = (s11i * ix * ix - 2.0 * s01 * ix * iy + s00i * iy * iy) / detSi
        same = self.cls[:, None] == dets["class_id"][None, :]
        size_err = np.abs(np.log((dets["lwh"][None, :, :] + 1e-3) / (self.lwh[:, None, :] + 1e-3))).mean(axis=2)
        spd_t = np.hypot(self.X[:, 2], self.X[:, 3])
        spd_d = np.hypot(dets["vel_xy"][:, 0], dets["vel_xy"][:, 1])
        denom = np.maximum(spd_t[:, None] * spd_d[None, :], 1e-9)
        hdot = (self.X[:, 2][:, None] * dets["vel_xy"][None, :, 0]
                + self.X[:, 3][:, None] * dets["vel_xy"][None, :, 1]) / denom
        both_moving = (spd_t[:, None] > 2.0) & (spd_d[None, :] > 2.0)
        hdg_pen = np.where(both_moving, 1.8 * (1.0 - hdot), 0.0)
        valid = same & (size_err <= 0.45) & ~(both_moving & (hdot < -0.20))
        if dets["emb"] is not None:
            cos = self.emb @ dets["emb"].T
            pair_emb = self.has_emb[:, None] & dets["emb_ok"][None, :]
            app = np.where(pair_emb, np.maximum(0.0, 1.0 - cos), 0.0)
            strong = pair_emb & (cos > 0.55)
            valid &= ~(pair_emb & (cos < 0.35))
            gate = np.where(strong, 22.0, 15.0)
            max_e = np.where(strong, 58.0, 32.0)
            valid &= (d2i <= gate) & (eu2 <= max_e**2)
            cost = 0.45 * d2i + 7.5 * app + 2.5 * size_err + hdg_pen
        else:
            valid &= (d2i <= 15.0) & (eu2 <= 32.0**2)
            cost = 0.45 * d2i + 2.5 * size_err + hdg_pen
        # stage-1 uses Mahalanobis cost; stage-2 mask is separate, so store geometry cost for stage 1
        d2, _, _ = self._pair_terms(dets, ego_xy)
        self._cost_stage1 = d2
        return cost, valid

    def _assign_stage(self, cost: np.ndarray, valid: np.ndarray, matched_tr: np.ndarray,
                      matched_det: np.ndarray) -> None:
        valid = valid & ~matched_tr[:, None] & ~matched_det[None, :]
        rows = np.flatnonzero(valid.any(axis=1))
        cols = np.flatnonzero(valid.any(axis=0))
        if rows.size == 0 or cols.size == 0:
            return
        sub_valid = valid[np.ix_(rows, cols)]
        C = np.where(sub_valid, cost[np.ix_(rows, cols)], BIG_COST)
        ri, ci = linear_sum_assignment(C)
        good = C[ri, ci] < BIG_COST * 0.5
        tr = rows[ri[good]]
        de = cols[ci[good]]
        matched_tr[tr] = True
        matched_det[de] = True
        self._map[tr] = de

    def _update_matched(self, matched_tr, dets, ego_xy, t, was_hidden) -> None:
        idx = np.flatnonzero(matched_tr)
        R = range_aware_R_xy(dets["pos_xy"], ego_xy)
        snap = was_hidden[idx]
        for_snap = idx[snap]
        if for_snap.size:
            js = self._map[for_snap]
            self.X[for_snap, :2] = dets["pos_xy"][js]
            Pn = np.zeros((for_snap.size, 4, 4))
            Pn[:, :2, :2] = R[js]
            if dets["has_vel"]:
                self.X[for_snap, 2:4] = 0.80 * dets["vel_xy"][js] + 0.20 * self.X[for_snap, 2:4]
                Pn[:, 2, 2] = Pn[:, 3, 3] = 0.85**2
            else:
                # no velocity measurement: keep the predicted velocity and its covariance
                Pn[:, 2:4, 2:4] = self.P[for_snap][:, 2:4, 2:4]
            self.P[for_snap] = Pn
        kf = idx[~snap]
        if kf.size:
            jj = self._map[kf]
            if dets["has_vel"]:
                Rm = np.zeros((kf.size, 4, 4))
                Rm[:, :2, :2] = R[jj]
                Rm[:, 2, 2] = Rm[:, 3, 3] = 0.85**2
                S = self.P[kf] + Rm
                K = self.P[kf] @ np.linalg.inv(S)
                z = np.concatenate([dets["pos_xy"][jj], dets["vel_xy"][jj]], axis=1)
                self.X[kf] = self.X[kf] + np.einsum("nij,nj->ni", K, z - self.X[kf])
                Pn = (np.eye(4)[None] - K) @ self.P[kf]
            else:
                # position-only update: H = [I2 0], velocity is corrected through the pos-vel covariance
                Pk = self.P[kf]
                S = Pk[:, :2, :2] + R[jj]
                K = Pk[:, :, :2] @ np.linalg.inv(S)
                innov = dets["pos_xy"][jj] - self.X[kf, :2]
                self.X[kf] = self.X[kf] + np.einsum("nij,nj->ni", K, innov)
                Pn = Pk - K @ Pk[:, :2, :]
            self.P[kf] = 0.5 * (Pn + np.transpose(Pn, (0, 2, 1)))
        j = self._map[idx]
        self.lwh[idx] = 0.8 * self.lwh[idx] + 0.2 * dets["lwh"][j]
        self.yaw[idx] = dets["yaw_rad"][j]
        self.z[idx] = dets["pos_z"][j]
        if dets["emb"] is not None:
            ok = dets["emb_ok"][j]
            e_new = 0.85 * self.emb[idx] + 0.15 * dets["emb"][j]
            e_new = e_new / np.maximum(np.linalg.norm(e_new, axis=1), 1e-12)[:, None]
            fresh = ~self.has_emb[idx]
            upd = np.where(fresh[:, None], dets["emb"][j], e_new)
            self.emb[idx] = np.where(ok[:, None], upd, self.emb[idx])
            self.has_emb[idx] |= ok
        self.last_seen[idx] = t
        self.visible[idx] = True
        self.p_exist[idx] = 0.98
        self.hits[idx] += 1
        for i in idx.tolist():
            self.road_grid.add_observation(int(self.id[i]), float(dets["pos_xy"][self._map[i], 0]),
                                           float(dets["pos_xy"][self._map[i], 1]), t)

    def _birth(self, j: int, dets, ego_xy, t) -> None:
        R0 = range_aware_R_xy(dets["pos_xy"][j:j + 1], ego_xy)[0]
        P0 = np.zeros((4, 4))
        P0[:2, :2] = R0
        # unknown velocity at birth gets a wide prior so position deltas can inform it
        P0[2, 2] = P0[3, 3] = (1.2 if dets["has_vel"] else 6.0)**2
        emb = np.zeros(EMB_DIM)
        has = False
        if dets["emb"] is not None and bool(dets["emb_ok"][j]):
            emb = dets["emb"][j].copy()
            has = True
        self.id = np.append(self.id, np.int64(self._next_id))
        self._next_id += 1
        self.X = np.concatenate([self.X, np.array([[dets["pos_xy"][j, 0], dets["pos_xy"][j, 1],
                                                    dets["vel_xy"][j, 0], dets["vel_xy"][j, 1]]])])
        self.P = np.concatenate([self.P, P0[None]])
        self.lwh = np.concatenate([self.lwh, dets["lwh"][j:j + 1]])
        self.yaw = np.append(self.yaw, dets["yaw_rad"][j])
        self.cls = np.append(self.cls, dets["class_id"][j])
        self.emb = np.concatenate([self.emb, emb[None]])
        self.has_emb = np.append(self.has_emb, has)
        self.z = np.append(self.z, dets["pos_z"][j])
        self.last_seen = np.append(self.last_seen, t)
        self.p_exist = np.append(self.p_exist, 0.88)
        self.visible = np.append(self.visible, True)
        self.hits = np.append(self.hits, np.int64(1))
        self.mode_probs = np.concatenate([self.mode_probs, np.array([[1.0, 0.0]])])
        self.lat_off = np.append(self.lat_off, 0.0)
        self.has_lat = np.append(self.has_lat, False)
        self.lane_locked = np.append(self.lane_locked, False)
        self.lane_tan = np.concatenate([self.lane_tan, np.zeros((1, 2))])
        self.lane_curv = np.append(self.lane_curv, 0.0)
        self._n += 1
        self.road_grid.add_observation(int(self.id[-1]), float(dets["pos_xy"][j, 0]), float(dets["pos_xy"][j, 1]), t)

    def _manage_unmatched(self, t: float, dt: float) -> None:
        n = self._n
        if n == 0:
            return
        seen_now = self.last_seen == t
        self.visible = seen_now
        age = t - self.last_seen
        drop = (~seen_now) & (age > self.horizon_s)
        drop |= (~seen_now) & (self.hits < 2) & (age > BIRTH_CONFIRM_S)
        hidden = ~seen_now & ~drop
        if dt > 0.0:
            decayed = self.p_exist * math.exp(-EXIST_DECAY_PER_S * dt)
            self.p_exist = np.where(hidden, np.clip(decayed, EXIST_FLOOR, 0.99), self.p_exist)
        conf_vis = seen_now & (self.hits >= 2)
        if hidden.any() and conf_vis.any():
            hv = np.flatnonzero(hidden)
            cv = np.flatnonzero(conf_vis)
            dx = self.X[hv, 0][:, None] - self.X[cv, 0][None, :]
            dy = self.X[hv, 1][:, None] - self.X[cv, 1][None, :]
            dist = np.hypot(dx, dy)
            same = self.cls[hv][:, None] == self.cls[cv][None, :]
            cos = self.emb[hv] @ self.emb[cv].T
            emb_ok = self.has_emb[hv][:, None] & self.has_emb[cv][None, :]
            dup = same & ((dist < 5.5) | ((dist < 12.0) & emb_ok & (cos > 0.60)))
            drop[hv[dup.any(axis=1)]] = True
        if drop.any():
            self._keep(~drop)

    def _enforce_capacity(self) -> None:
        if self._n <= self.max_tracks:
            return
        # drop lowest priority first: tentative, then hidden low p_exist, then oldest id last
        tentative = self.hits < 2
        hidden = ~self.visible
        priority = (tentative.astype(np.float64) * 4.0 + hidden.astype(np.float64) * 2.0
                    + (1.0 - self.p_exist))
        order = np.lexsort((self.id, -priority))  # highest priority-to-drop first? 
        # lexsort last key primary: sort by -priority ascending => lowest -priority (highest drop priority) first
        drop_n = self._n - self.max_tracks
        drop_idx = order[:drop_n]
        keep = np.ones(self._n, dtype=bool)
        keep[drop_idx] = False
        self._keep(keep)

    def _keep(self, keep: np.ndarray) -> None:
        for name in self._FIELDS:
            setattr(self, name, getattr(self, name)[keep])
        self._n = int(self.id.shape[0])

    def _build_snapshot(self, t: float) -> BevMemorySnapshotV2:
        order = np.argsort(self.id, kind="stable")
        n = self._n
        age = np.maximum(0.0, t - self.last_seen[order]) if n else np.zeros(0)
        vis = self.visible[order]
        tentative = self.hits[order] < 2
        vis_state = np.where(tentative, VIS_TENTATIVE, np.where(vis, VIS_VISIBLE, VIS_HIDDEN)).astype(np.int8)
        pos = np.zeros((n, 3), dtype=np.float32)
        if n:
            pos[:, :2] = self.X[order, :2]
            pos[:, 2] = self.z[order]
        p_exist = self.p_exist[order].astype(np.float32)
        return BevMemorySnapshotV2(
            t_s=float(t),
            horizon_s=float(self.horizon_s),
            track_id=self.id[order].astype(np.int64),
            pos_xyz=pos,
            vel_xy=self.X[order, 2:4].astype(np.float32) if n else np.zeros((0, 2), np.float32),
            size_lwh=self.lwh[order].astype(np.float32),
            yaw_rad=self.yaw[order].astype(np.float32),
            class_id=self.cls[order].astype(np.int32),
            age_s=age.astype(np.float32),
            visible=vis.astype(np.bool_),
            confidence=p_exist.copy(),
            cov_xy=self.P[order][:, :2, :2].astype(np.float32) if n else np.zeros((0, 2, 2), np.float32),
            p_exist=p_exist,
            vis_state=vis_state,
            mode_probs=self.mode_probs[order].astype(np.float32),
            schema_version=SNAPSHOT_V2_VERSION,
        )
