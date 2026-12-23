"""Hidden-object memory for the Reality View BEV, and the seen-over-guess lock (Redesigner, first principles).

Michael (2026-12-15): cars seen briefly and then occluded stay accounted for behind the occluder (no blank spots),
but remembered hidden objects are NEVER drawn into the splat/dot render; they reach the RV AI model only as a BEV
channel. The BEV is never a driving-model input (planner / actuation / safety do not import this module; see
scripts/test_rv_hidden_bev.py G3). Where the pretrained model guesses never-seen areas, a cell once seen keeps the
real view (a guess never overwrites it).

Design: no object instances, boxes or tracker. The render memory (rv_far_view.WorldMemory) already refuses vehicle
points; this module keeps exactly those points, as a 2D world grid of "vehicle seen here at t" cells:
- ``HiddenObjectBev``: cell (0.5 m, world xy) -> last time a vehicle point fell in it (+ its height). Confidence
  falls linearly from 1 (just seen) to 0 at the ONE RV memory horizon ``rv_far_view.MEMORY_MAX_AGE_S`` (15 s);
  older cells are pruned. A cell is dropped early only when the live view saw THROUGH it: at least
  ``HIDDEN_SEE_THROUGH_MIN_PTS`` ground points on the same azimuth from the ego lie more than
  ``HIDDEN_SEE_THROUGH_M`` beyond it (a ground ray from a ~1.2 m camera passes a car-height spot below car height,
  so it would have hit the car). Occluded cells get no such points and are kept. A vehicle point seen this tick
  re-stamps its cell after the carve, so a visible car is never dropped.
- ``SeenOverGuess``: world cell -> colour + state (GUESS / SEEN). Seen always writes (newest real view wins); a
  guess only fills a cell that has neither (world-anchored, so a later guess does not flicker it). Over the cap,
  guesses are evicted before seen cells (oldest first).
Trade-off: no motion model, so a car that keeps moving while hidden is remembered where it was last seen (with
decaying confidence), not extrapolated. The grid needs no instance ids, which the RV cloud does not have.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from python.viz.rv_far_view import MEMORY_MAX_AGE_S as HIDDEN_MAX_AGE_S  # the ONE RV memory horizon (15 s)

HIDDEN_CELL_M: float = 0.5
HIDDEN_MAX_CELLS: int = 200_000
HIDDEN_BYTES_PER_CELL: int = 8 + 8 + 4  # key int64, last-seen float64, height float32
HIDDEN_AZ_BINS: int = 1440  # 0.25 deg azimuth bins for the see-through test
HIDDEN_SEE_THROUGH_M: float = 1.0
HIDDEN_SEE_THROUGH_MIN_PTS: int = 2

BEV_RES_M: float = 0.5
BEV_X_M: tuple[float, float] = (-32.0, 32.0)  # ego right
BEV_Y_M: tuple[float, float] = (-32.0, 64.0)  # ego forward; row 0 is the far front edge
BEV_SHAPE: tuple[int, int] = (int(round((BEV_Y_M[1] - BEV_Y_M[0]) / BEV_RES_M)),
                              int(round((BEV_X_M[1] - BEV_X_M[0]) / BEV_RES_M)))

NONE, GUESS, SEEN = 0, 1, 2
GUESS_CELL_M: float = 0.5
GUESS_MAX_CELLS: int = 1_000_000
GUESS_BYTES_PER_CELL: int = 8 + 3 + 1 + 8  # key int64, rgb, state, write order int64

_OFF = 1 << 30


def _keys(xy: np.ndarray, cell_m: float) -> np.ndarray:
    q = np.floor(np.asarray(xy, np.float64)[:, :2] / cell_m).astype(np.int64) + _OFF
    return (q[:, 0] << 31) | q[:, 1]


def _centres(keys: np.ndarray, cell_m: float) -> np.ndarray:
    qx = (keys >> 31) - _OFF
    qy = (keys & ((1 << 31) - 1)) - _OFF
    return np.stack([(qx + 0.5) * cell_m, (qy + 0.5) * cell_m], axis=1)


def bev_index(x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BEV (row, col, inside) of ego-frame ground positions (x right, y forward, m)."""
    x = np.asarray(x, np.float64).reshape(-1)
    y = np.asarray(y, np.float64).reshape(-1)
    c = np.floor((x - BEV_X_M[0]) / BEV_RES_M)
    r = np.floor((BEV_Y_M[1] - y) / BEV_RES_M)
    ok = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (c < BEV_SHAPE[1]) & (r >= 0) & (r < BEV_SHAPE[0])
    return np.where(ok, r, 0).astype(np.int64), np.where(ok, c, 0).astype(np.int64), ok


class HiddenObjectBev:
    """World grid of recently seen vehicle cells -> a BEV confidence channel. Never rendered."""

    def __init__(self, cell_m: float = HIDDEN_CELL_M, max_age_s: float = HIDDEN_MAX_AGE_S,
                 max_cells: int = HIDDEN_MAX_CELLS):
        if not (cell_m > 0 and max_age_s > 0 and max_cells > 0):
            raise ValueError("hidden-object memory parameters must be positive")
        self.cell_m, self.max_age_s, self.max_cells = float(cell_m), float(max_age_s), int(max_cells)
        self._key = np.empty(0, np.int64)
        self._t = np.empty(0, np.float64)
        self._z = np.empty(0, np.float32)

    def __len__(self) -> int:
        return int(self._key.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self._key.nbytes + self._t.nbytes + self._z.nbytes)

    def _keep(self, keep: np.ndarray) -> None:
        self._key, self._t, self._z = self._key[keep], self._t[keep], self._z[keep]

    def _carve(self, p: np.ndarray, eye_xy) -> None:
        """Drop cells the live view saw through (>= MIN_PTS ground points beyond them on the same azimuth)."""
        if len(self) == 0 or p.shape[0] == 0:
            return
        eye = np.asarray(eye_xy, np.float64).reshape(2)
        two_pi = 2.0 * np.pi

        def polar(xy):
            d = xy - eye
            b = (np.floor((np.arctan2(d[:, 0], d[:, 1]) + np.pi) / two_pi * HIDDEN_AZ_BINS).astype(np.int64)
                 % HIDDEN_AZ_BINS)
            return b, np.hypot(d[:, 0], d[:, 1])

        cb, cr = polar(_centres(self._key, self.cell_m))
        gb, gr = polar(p[:, :2])
        sel = np.isin(gb, cb)
        if not sel.any():
            return
        gb, gr = gb[sel], gr[sel]
        order = np.lexsort((gr, gb))
        gb, gr = gb[order], gr[order]
        ub, first, cnt = np.unique(gb, return_index=True, return_counts=True)
        k = HIDDEN_SEE_THROUGH_MIN_PTS
        reach = np.full(HIDDEN_AZ_BINS, -np.inf)
        enough = cnt >= k
        reach[ub[enough]] = gr[(first + cnt - k)[enough]]  # k-th farthest ground range in the bin
        self._keep(~(reach[cb] > cr + HIDDEN_SEE_THROUGH_M))

    def observe(self, world_pts, vehicle, t_s: float, eye_xy=None, ground=None) -> None:
        """One tick: carve with the live ground points (needs eye_xy + ground), stamp vehicle cells, prune."""
        p = np.asarray(world_pts, np.float64).reshape(-1, 3)
        veh = np.asarray(vehicle, bool).reshape(-1)
        if veh.shape[0] != p.shape[0]:
            raise ValueError("points / vehicle mask disagree")
        fin = np.all(np.isfinite(p), axis=1)
        if eye_xy is not None and ground is not None:
            g = np.asarray(ground, bool).reshape(-1) & ~veh & fin
            self._carve(p[g], eye_xy)
        v = p[veh & fin]
        if v.shape[0]:
            k = _keys(v, self.cell_m)
            uk, inv = np.unique(k, return_inverse=True)
            z = (np.bincount(inv, weights=v[:, 2]) / np.bincount(inv)).astype(np.float32)
            old = ~np.isin(self._key, uk)
            self._key = np.concatenate([self._key[old], uk])
            self._t = np.concatenate([self._t[old], np.full(uk.shape[0], float(t_s))])
            self._z = np.concatenate([self._z[old], z])
        self.prune(t_s)

    def prune(self, t_now: float) -> None:
        keep = (float(t_now) - self._t) <= self.max_age_s
        if int(keep.sum()) > self.max_cells:
            idx = np.nonzero(keep)[0]
            newest = idx[np.argsort(-self._t[idx], kind="stable")[: self.max_cells]]
            keep = np.zeros_like(keep)
            keep[newest] = True
        if not keep.all():
            self._keep(keep)

    def cells(self, t_now: float):
        """(world centre (N, 3), confidence (N,), last seen t (N,)) of cells within the horizon at t_now."""
        age = float(t_now) - self._t
        k = age <= self.max_age_s
        c = _centres(self._key[k], self.cell_m)
        conf = np.clip(1.0 - np.maximum(age[k], 0.0) / self.max_age_s, 0.0, 1.0)
        return np.column_stack([c, self._z[k].astype(np.float64)]), conf, self._t[k]

    def bev(self, t_now: float, to_ego: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Ego-frame BEV channel (BEV_SHAPE float32, 0..1): max confidence of remembered vehicle cells."""
        out = np.zeros(BEV_SHAPE, np.float32)
        cen, conf, _ = self.cells(t_now)
        live = conf > 0
        if not live.any():
            return out
        e = np.asarray(to_ego(cen[live]), np.float64).reshape(-1, 3)
        r, c, ok = bev_index(e[:, 0], e[:, 1])
        np.maximum.at(out, (r[ok], c[ok]), conf[live][ok].astype(np.float32))
        return out


class SeenOverGuess:
    """World cell -> colour with a state: a guess fills only never-seen, never-guessed cells; seen always wins."""

    def __init__(self, cell_m: float = GUESS_CELL_M, max_cells: int = GUESS_MAX_CELLS):
        if not (cell_m > 0 and max_cells > 0):
            raise ValueError("seen/guess parameters must be positive")
        self.cell_m, self.max_cells = float(cell_m), int(max_cells)
        self._key = np.empty(0, np.int64)  # sorted
        self._rgb = np.empty((0, 3), np.uint8)
        self._st = np.empty(0, np.uint8)
        self._ord = np.empty(0, np.int64)
        self._n = 0

    def __len__(self) -> int:
        return int(self._key.shape[0])

    def _find(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = np.searchsorted(self._key, k)
        hit = i < self._key.shape[0]
        hit[hit] = self._key[i[hit]] == k[hit]
        return i, hit

    def put(self, world_xy, rgb, seen: bool) -> None:
        k = _keys(np.asarray(world_xy, np.float64).reshape(-1, 2), self.cell_m)
        c = np.asarray(rgb, np.uint8).reshape(-1, 3)
        if k.shape[0] != c.shape[0]:
            raise ValueError("cells / colours disagree")
        last = k.shape[0] - 1 - np.unique(k[::-1], return_index=True)[1]  # last write per cell in the batch
        k, c = k[last], c[last]
        i, hit = self._find(k)
        self._n += 1
        if seen:
            self._rgb[i[hit]] = c[hit]
            self._st[i[hit]] = SEEN
            self._ord[i[hit]] = self._n
        new = ~hit
        if new.any():
            st = SEEN if seen else GUESS
            keys = np.concatenate([self._key, k[new]])
            o = np.argsort(keys, kind="stable")
            self._key = keys[o]
            self._rgb = np.concatenate([self._rgb, c[new]])[o]
            self._st = np.concatenate([self._st, np.full(int(new.sum()), st, np.uint8)])[o]
            self._ord = np.concatenate([self._ord, np.full(int(new.sum()), self._n, np.int64)])[o]
        if len(self) > self.max_cells:
            # evict guesses first, then seen; oldest write first
            drop = np.lexsort((self._ord, self._st == SEEN))[: len(self) - self.max_cells]
            keep = np.ones(len(self), bool)
            keep[drop] = False
            self._key, self._rgb, self._st, self._ord = self._key[keep], self._rgb[keep], self._st[keep], self._ord[keep]

    def get(self, world_xy) -> tuple[np.ndarray, np.ndarray]:
        """(rgb (N, 3) uint8, state (N,) NONE / GUESS / SEEN) for world xy positions."""
        k = _keys(np.asarray(world_xy, np.float64).reshape(-1, 2), self.cell_m)
        i, hit = self._find(k)
        rgb = np.zeros((k.shape[0], 3), np.uint8)
        st = np.full(k.shape[0], NONE, np.uint8)
        rgb[hit] = self._rgb[i[hit]]
        st[hit] = self._st[i[hit]]
        return rgb, st
