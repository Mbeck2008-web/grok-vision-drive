"""Hidden-object memory for the Reality View BEV conditioning ONLY (rv-bev-objmem, prereg docs/rv_bev_objmem_prereg.md D2).

Per tracked dynamic object (CAR / TRUCK / TRUCK_TRAILERS points) keep the last world box (centre, yaw, extents, z range), velocity and
last-seen time; propagate at constant velocity for up to OBJ_MAX_AGE_S (== the RV memory age cap, 15 s) with confidence decaying
linearly to 0 there; drop an object when a live view shows its propagated footprint empty (contradicted).

Velocity only from consistent views (prereg addendum 2, A2-1): a matched detection whose box is SMALLER than the stored one by more than
OBJ_VEL_EXTENT_TOL_M is a partial view (the visible-part centroid jumps with the visible share, which a one-step difference would read as a
velocity): the stored box and velocity are kept (centre propagated), only t_seen is refreshed; a LARGER box (more of the car seen) replaces
the stored one without a velocity update. No smoothing, no lower speed cap, never run on real vehicle clouds (clip015 has none).

Consumers: python/viz/rv_diff_cond.py (extra BEV conditioning planes, opt-in) and the AC1 eval script only. Never drawn into the splat /
dot render, never a driving-model input, no safety-path imports (numpy + stdlib + the age constant from rv_bev_densify only; pinned by scripts/test_rv_bev_objmem.py O10).
World frame = z up, metres. Deterministic: the result does not depend on the order of the input points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python.viz.rv_bev_densify import MEMORY_FILL_MAX_AGE_S

OBJ_MAX_AGE_S: float = MEMORY_FILL_MAX_AGE_S  # bound to the one RV memory age constant (rv_far_view.MEMORY_MAX_AGE_S), no literal here
OBJ_CELL_M = 0.4  # clustering / footprint grid
OBJ_MIN_PTS = 15  # a vehicle component with fewer points is not an object
OBJ_MIN_EXTENT_M = 0.5  # each box extent is at least this
ASSOC_GATE_M = 3.0  # propagated centre -> detection centre gate
OBJ_MAX_SPEED_MPS = 60.0
OBJ_VEL_EXTENT_TOL_M = 0.3  # a half extent this much smaller than the stored one = partial view: no velocity update (< one 0.4 m cell)
CONTRA_FRAC = 0.5  # share of footprint cells seen empty that drops an unmatched object
CONTRA_MIN_CELLS = 2
OBJ_MAX_OBJECTS = 512  # RAM bound: the most recently seen are kept
_NB8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


@dataclass(frozen=True)
class ObjBoxes:
    """Objects at a query time, sorted by id. centre / vel are world xy; yaw (rad) is the box's long axis; half = half extents."""

    ids: np.ndarray
    cls: np.ndarray
    centre: np.ndarray
    yaw: np.ndarray
    half: np.ndarray
    z0: np.ndarray
    z1: np.ndarray
    vel: np.ndarray
    conf: np.ndarray
    age: np.ndarray


def _cells(xy: np.ndarray) -> np.ndarray:
    return np.floor(xy / OBJ_CELL_M).astype(np.int64)


def _components(cells: np.ndarray):
    """8-connected components of integer cells (N x 2, unique); deterministic labels in sorted-cell order."""
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    idx = {(int(cells[i, 0]), int(cells[i, 1])): int(i) for i in order}
    lab = np.full(cells.shape[0], -1, np.int64)
    n = 0
    for i in order:
        if lab[i] >= 0:
            continue
        stack = [int(i)]
        lab[i] = n
        while stack:
            j = stack.pop()
            cx, cy = int(cells[j, 0]), int(cells[j, 1])
            for dx, dy in _NB8:
                k = idx.get((cx + dx, cy + dy))
                if k is not None and lab[k] < 0:
                    lab[k] = n
                    stack.append(k)
        n += 1
    return lab, n


def _norm_yaw(a: float) -> float:
    a = math.fmod(a, math.pi)
    if a <= -math.pi / 2:
        a += math.pi
    elif a > math.pi / 2:
        a -= math.pi
    return a


def detect(p: np.ndarray, lab: np.ndarray):
    """Objects in one tick's vehicle points: list of (centre xy, yaw, half xy, z0, z1, cls), deterministic order."""
    if p.shape[0] == 0:
        return []
    o = np.lexsort((p[:, 2], p[:, 1], p[:, 0]))  # canonical point order -> order-independent sums
    p, lab = p[o], lab[o]
    pc = _cells(p[:, :2])
    uc, inv = np.unique(pc, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    clab, n = _components(uc)
    plab = clab[inv]
    out = []
    for c in range(n):
        m = plab == c
        if int(m.sum()) < OBJ_MIN_PTS:
            continue
        q = p[m]
        xy = q[:, :2]
        mu = xy.mean(0)
        d = xy - mu
        cov = d.T @ d / max(1, xy.shape[0])
        w, v = np.linalg.eigh(cov)
        ax = v[:, int(np.argmax(w))]
        yaw = _norm_yaw(math.atan2(float(ax[1]), float(ax[0])))
        cy, sy = math.cos(yaw), math.sin(yaw)
        a = d[:, 0] * cy + d[:, 1] * sy
        b = -d[:, 0] * sy + d[:, 1] * cy
        mid_a, mid_b = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
        centre = mu + np.array([mid_a * cy - mid_b * sy, mid_a * sy + mid_b * cy])
        half = np.maximum([(a.max() - a.min()) / 2, (b.max() - b.min()) / 2], OBJ_MIN_EXTENT_M / 2)
        vals, cnt = np.unique(lab[m], return_counts=True)
        out.append((centre, yaw, np.asarray(half, np.float64), float(q[:, 2].min()), float(q[:, 2].max()), int(vals[np.argmax(cnt)])))
    return out


def footprint_cells(centre, yaw: float, half) -> np.ndarray:
    """OBJ_CELL_M cells whose centres lie inside the oriented box footprint (at least the centre's cell)."""
    r = float(np.hypot(half[0], half[1])) + OBJ_CELL_M
    lo = _cells(np.asarray(centre, np.float64) - r)
    hi = _cells(np.asarray(centre, np.float64) + r)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    cc = np.stack([gx.ravel(), gy.ravel()], 1)
    d = (cc + 0.5) * OBJ_CELL_M - np.asarray(centre, np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    a = d[:, 0] * c + d[:, 1] * s
    b = -d[:, 0] * s + d[:, 1] * c
    inside = (np.abs(a) <= half[0]) & (np.abs(b) <= half[1])
    return cc[inside] if inside.any() else _cells(np.asarray(centre, np.float64)[None])


def _keys(c: np.ndarray) -> np.ndarray:
    return (c[:, 0].astype(np.int64) << 32) + (c[:, 1].astype(np.int64) & 0xFFFFFFFF)


class ObjectMemory:
    """World-frame memory of dynamic objects (see module doc). ingest() one tick at a time in time order; query(t) any time."""

    def __init__(self, max_age_s: float = OBJ_MAX_AGE_S):
        if not (math.isfinite(max_age_s) and max_age_s > 0):
            raise ValueError(f"max_age_s must be finite and > 0, got {max_age_s!r}")
        self.max_age_s = float(max_age_s)
        self._next = 0
        self._id = np.empty(0, np.int64)
        self._cls = np.empty(0, np.int64)
        self._c = np.empty((0, 2))
        self._yaw = np.empty(0)
        self._half = np.empty((0, 2))
        self._z0 = np.empty(0)
        self._z1 = np.empty(0)
        self._v = np.empty((0, 2))
        self._t = np.empty(0)

    def __len__(self) -> int:
        return int(self._id.size)

    def _select(self, idx) -> None:
        for k in ("_id", "_cls", "_c", "_yaw", "_half", "_z0", "_z1", "_v", "_t"):
            setattr(self, k, getattr(self, k)[idx])

    def ingest(self, pts, labels, source, t, *, vehicle_ids, held_out_source=None) -> None:
        """One tick of CAMERA points (source >= 0), world frame, seen at time t (s)."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        lab = np.asarray(labels).reshape(-1).astype(np.int64)
        src = np.asarray(source).reshape(-1).astype(np.int64)
        if not (p.shape[0] == lab.shape[0] == src.shape[0]):
            raise ValueError(f"pts {p.shape} / labels {lab.shape} / source {src.shape} mismatch")
        if np.any(src < 0):
            raise ValueError("object memory ingests camera points only (source >= 0)")
        keep = np.all(np.isfinite(p), axis=1)
        if held_out_source is not None:
            keep &= src != int(held_out_source)
        p, lab = p[keep], lab[keep]
        if self._id.size:  # age prune
            self._select(np.nonzero((t - self._t) < self.max_age_s)[0])
        veh = np.isin(lab, np.asarray(sorted(vehicle_ids), np.int64))
        dets = detect(p[veh], lab[veh])
        n_obj = self._id.size
        matched_obj = np.zeros(n_obj, bool)
        matched_det = np.zeros(len(dets), bool)
        if n_obj and dets:
            pred = self._c + self._v * (t - self._t)[:, None]
            dc = np.stack([d[0] for d in dets])
            dist = np.hypot(pred[:, 0:1] - dc[None, :, 0], pred[:, 1:2] - dc[None, :, 1])
            cand = [(float(dist[i, j]), int(self._id[i]), j, i) for i in range(n_obj) for j in range(len(dets)) if dist[i, j] <= ASSOC_GATE_M]
            for _, _, j, i in sorted(cand):
                if matched_obj[i] or matched_det[j]:
                    continue
                matched_obj[i] = matched_det[j] = True
                centre, yaw, half, z0, z1, cls = dets[j]
                dt = t - self._t[i]
                hs_old, hs_new = np.sort(self._half[i]), np.sort(half)
                if np.any(hs_new < hs_old - OBJ_VEL_EXTENT_TOL_M):  # partial view: keep the fuller box and the velocity, only refresh t_seen
                    self._c[i] = self._c[i] + self._v[i] * max(dt, 0.0)
                    self._t[i] = t
                    continue
                if dt > 0 and not np.any(hs_new > hs_old + OBJ_VEL_EXTENT_TOL_M):  # consistent view: velocity from the centre shift
                    v = (centre - self._c[i]) / dt
                    sp = float(np.hypot(v[0], v[1]))
                    self._v[i] = v * (OBJ_MAX_SPEED_MPS / sp) if sp > OBJ_MAX_SPEED_MPS else v
                self._c[i], self._yaw[i], self._half[i], self._z0[i], self._z1[i], self._cls[i], self._t[i] = centre, yaw, half, z0, z1, cls, t
        drop = np.zeros(n_obj, bool)
        if n_obj and (~matched_obj).any() and p.shape[0]:
            vk = np.unique(_keys(_cells(p[veh, :2]))) if veh.any() else np.empty(0, np.int64)
            for i in np.nonzero(~matched_obj)[0]:
                low = ~veh & (p[:, 2] <= self._z1[i])
                if not low.any():
                    continue
                sk = np.unique(_keys(_cells(p[low, :2])))
                fk = _keys(footprint_cells(self._c[i] + self._v[i] * (t - self._t[i]), float(self._yaw[i]), self._half[i]))
                empty = np.isin(fk, sk) & ~np.isin(fk, vk)
                ne = int(empty.sum())
                if ne >= CONTRA_MIN_CELLS and ne >= CONTRA_FRAC * fk.size:
                    drop[i] = True
        if drop.any():
            self._select(np.nonzero(~drop)[0])
        new = [d for d, mt in zip(dets, matched_det) if not mt]
        if new:
            k = len(new)
            self._id = np.concatenate([self._id, np.arange(self._next, self._next + k, dtype=np.int64)])
            self._next += k
            self._cls = np.concatenate([self._cls, np.array([d[5] for d in new], np.int64)])
            self._c = np.concatenate([self._c, np.stack([d[0] for d in new])])
            self._yaw = np.concatenate([self._yaw, np.array([d[1] for d in new])])
            self._half = np.concatenate([self._half, np.stack([d[2] for d in new])])
            self._z0 = np.concatenate([self._z0, np.array([d[3] for d in new])])
            self._z1 = np.concatenate([self._z1, np.array([d[4] for d in new])])
            self._v = np.concatenate([self._v, np.zeros((k, 2))])
            self._t = np.concatenate([self._t, np.full(k, t)])
        if self._id.size > OBJ_MAX_OBJECTS:
            keep_i = np.lexsort((-self._id, self._t))[-OBJ_MAX_OBJECTS:]
            self._select(np.sort(keep_i))
        o = np.argsort(self._id, kind="stable")
        self._select(o)

    def query(self, t_now) -> ObjBoxes:
        """Objects with 0 <= age < max_age_s at t_now, propagated at constant velocity, conf = 1 - age / max_age_s."""
        t_now = float(t_now)
        if not math.isfinite(t_now):
            raise ValueError(f"t_now must be finite, got {t_now!r}")
        age = t_now - self._t
        ok = (age >= 0.0) & (age < self.max_age_s)
        a = age[ok]
        return ObjBoxes(self._id[ok].copy(), self._cls[ok].copy(), self._c[ok] + self._v[ok] * a[:, None], self._yaw[ok].copy(),
                        self._half[ok].copy(), self._z0[ok].copy(), self._z1[ok].copy(), self._v[ok].copy(), 1.0 - a / self.max_age_s, a)
