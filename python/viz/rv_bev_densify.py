"""Reality View 3-D densify: fuse the rig cameras in a world-frame BEV and close small GROUND holes before rendering.

Spec: /workspace/shared-cache/handoffs/rv_diff_next_breaker_3d.md (CHANGE 7:52 AM CT, Michael: all cameras together in 3-D via the
BEV, not 2-D image smoothing). Decisions + invariants: scratch/rv3d/prereg_invariants.md.

What it does, per tick (no state between calls):
- bins every camera point (and optional world-memory points) into a 0.2 m BEV grid in the WORLD frame (z up): per cell ground
  height (lower median), z range, mean colour, label mode, seen / hidden / dynamic / ground tags and the source-camera count;
- fills small holes on the ground plane only: an EMPTY cell with >= FILL_MIN_DONORS ground neighbours of its 8, a donor height
  spread <= FILL_DONOR_DZ_M and no dynamic cell in its 3x3 gets ONE ground point at the cell centre (mean donor height / colour);
- caps the splat footprint of ground camera points whose 4 neighbour cells are covered, so near road points stop rendering as
  big squares (render_splats then sizes every splat by fy * foot / depth);
- reports cross-camera agreement (colour / height disagreement p50 / p95 over cells seen by >= 2 cameras).

Never: a new point above the donors or with a non-ground label (no vertical structure), a fill next to a dynamic cell, a
change to an original point's position / colour / label, a point dropped for distance. The held-out camera is removed first and
cannot influence anything. Offline / review only (BEV is never a driving-model input); NumPy only; no safety-path imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BEV_CELL_M: float = 0.2
BEV_MIN_CELL_M: float = 0.01
BEV_MAX_ABS_M: float = 1.0e6  # |x| or |y| beyond this: passes through untouched, outside the BEV (never dropped)
GROUND_FLAT_TOL_M: float = 0.15  # a ground cell's own camera-point z spread must be <= this
FILL_MIN_DONORS: int = 5  # of the 8 neighbours: a straight edge (3) never grows, a hole (>= 5) closes
FILL_MAX_PASSES: int = 2
FILL_DONOR_DZ_M: float = 0.25  # donor ground-height spread above this (curb, step): no fill
FILL_FOOT_GAIN: float = 1.5  # fill splat side = this x cell (covers the cell diagonal, 1.414)
FOOT_CELL_GAIN: float = 1.5  # covered ground camera point: foot = min(foot, this x cell)
SRC_MEMORY: int = -1
SRC_FILL: int = -2
_OFF = np.int64(1 << 30)  # |cell index| < 2**30 (BEV_MAX_ABS_M / BEV_MIN_CELL_M = 1e8): keys never overflow int64
_NB8 = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0))
_NB4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def cell_keys(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """(ix, iy) int64 cell indices -> one sortable int64 key."""
    return (np.asarray(ix, np.int64) + _OFF) * (np.int64(1) << 32) + (np.asarray(iy, np.int64) + _OFF)


def decode_keys(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, np.int64)
    return (k >> 32) - _OFF, (k & np.int64(0xFFFFFFFF)) - _OFF


def _in_sorted(sorted_keys: np.ndarray, q: np.ndarray) -> np.ndarray:
    if sorted_keys.size == 0 or q.size == 0:
        return np.zeros(q.shape, bool)
    pos = np.searchsorted(sorted_keys, q)
    pos = np.minimum(pos, sorted_keys.size - 1)
    return sorted_keys[pos] == q


def _voxel_point_order(pk: np.ndarray, iz: np.ndarray, ck: np.ndarray) -> np.ndarray:
    """Same permutation as np.lexsort((y, x, z, iz, ck)) (stable; keys least significant first), cheaper: sort on (ck, iz, z) only and
    re-sort by (x, y) just the runs of points whose (ck, iz, z) are all equal (the only places the last two keys can matter)."""
    z = pk[:, 2]
    o = np.lexsort((z, iz, ck))
    if o.size < 2:
        return o
    gk, gz, zz = ck[o], iz[o], z[o]
    same = (gk[1:] == gk[:-1]) & (gz[1:] == gz[:-1]) & (zz[1:] == zz[:-1])
    if not same.any():
        return o
    rid = np.cumsum(np.r_[True, ~same]) - 1
    idx = np.nonzero(np.bincount(rid)[rid] > 1)[0]
    sub = o[idx]
    o = o.copy()
    o[idx] = sub[np.lexsort((pk[sub, 1], pk[sub, 0], rid[idx]))]  # stable: full ties keep their input order, as in the 5-key sort
    return o


def _group_mode(g: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """Most common value of v per group id g in [0, n); ties -> smallest value; empty group -> -1."""
    out = np.full(n, -1, np.int32)
    if g.size == 0:
        return out
    o = np.lexsort((v, g))
    gs, vs = g[o], v[o]
    start = np.ones(gs.size, bool)
    start[1:] = (gs[1:] != gs[:-1]) | (vs[1:] != vs[:-1])
    si = np.nonzero(start)[0]
    cnt = np.diff(np.append(si, gs.size))
    rg, rv = gs[si], vs[si]
    pick = np.lexsort((rv, -cnt, rg))
    rg, rv = rg[pick], rv[pick]
    first = np.ones(rg.size, bool)
    first[1:] = rg[1:] != rg[:-1]
    out[rg[first]] = rv[first].astype(np.int32)
    return out


@dataclass(frozen=True)
class BevGrid:
    """Sparse BEV grid, cells sorted by key. point_cell maps each input point to its cell (-1 = outside the BEV)."""

    cell_m: float
    keys: np.ndarray
    z_ground: np.ndarray
    z_min: np.ndarray
    z_max: np.ndarray
    rgb: np.ndarray
    label: np.ndarray
    n_cam_pts: np.ndarray
    cam_mask: np.ndarray
    cam_count: np.ndarray
    seen: np.ndarray
    hidden: np.ndarray
    dynamic: np.ndarray
    ground: np.ndarray
    point_cell: np.ndarray


def _validate(pts, cols, labels, source):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    c = np.asarray(cols, np.uint8).reshape(-1, 3)
    lab = np.asarray(labels).reshape(-1).astype(np.int64)
    src = np.asarray(source).reshape(-1).astype(np.int64)
    if not (c.shape[0] == lab.shape[0] == src.shape[0] == p.shape[0]):
        raise ValueError(f"pts {p.shape} / cols {c.shape} / labels {lab.shape} / source {src.shape} mismatch")
    if src.size and (src.max() > 62 or src.min() < SRC_MEMORY):
        raise ValueError("source must be a rig camera index 0..62 or SRC_MEMORY")
    return p, c, lab, src


def _empty_grid(cell_m: float, n: int) -> BevGrid:
    e = np.empty(0)
    i64 = np.empty(0, np.int64)
    b = np.empty(0, bool)
    return BevGrid(float(cell_m), i64, e, e, e, np.empty((0, 3), np.uint8), np.empty(0, np.int32), i64, i64, i64,
                   b, b, b, b, np.full(n, -1, np.int64))


def build_bev(pts, cols, labels, source, *, ground_ids, dynamic_ids, cell_m: float = BEV_CELL_M) -> BevGrid:
    """Bin camera (source >= 0) and memory (source == SRC_MEMORY) points into the BEV."""
    if not (isinstance(cell_m, (int, float)) and math.isfinite(cell_m) and cell_m >= BEV_MIN_CELL_M):
        raise ValueError(f"cell_m must be finite and >= {BEV_MIN_CELL_M}, got {cell_m!r}")
    p, c, lab, src = _validate(pts, cols, labels, source)
    n = p.shape[0]
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= BEV_MAX_ABS_M)
    oi = np.nonzero(ok)[0]
    if oi.size == 0:
        return _empty_grid(cell_m, n)
    point_cell = np.full(n, -1, np.int64)
    ix = np.floor(p[oi, 0] / cell_m).astype(np.int64)
    iy = np.floor(p[oi, 1] / cell_m).astype(np.int64)
    keys, inv = np.unique(cell_keys(ix, iy), return_inverse=True)
    inv = inv.reshape(-1)
    point_cell[oi] = inv
    m = keys.size
    cam = src[oi] >= 0
    ci, cinv = oi[cam], inv[cam]
    n_cam = np.bincount(cinv, minlength=m).astype(np.int64)
    n_mem = np.bincount(inv[~cam], minlength=m).astype(np.int64)
    z_ground = np.full(m, np.nan)
    z_min = np.full(m, np.nan)
    z_max = np.full(m, np.nan)
    rgb = np.zeros((m, 3), np.uint8)
    cam_mask = np.zeros(m, np.int64)
    if ci.size:
        z = p[ci, 2]
        o = np.lexsort((z, cinv))
        zs, gs = z[o], cinv[o]
        starts = np.nonzero(np.r_[True, gs[1:] != gs[:-1]])[0]
        cnt = np.diff(np.append(starts, gs.size))
        g = gs[starts]
        z_min[g] = zs[starts]
        z_max[g] = zs[starts + cnt - 1]
        z_ground[g] = zs[starts + (cnt - 1) // 2]
        sums = np.stack([np.bincount(cinv, weights=c[ci, k].astype(np.float64), minlength=m) for k in range(3)], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where((n_cam > 0)[:, None], sums / np.maximum(n_cam, 1)[:, None], 0.0)  # memory-only cell: rgb 0
        rgb = np.clip(np.rint(mean), 0, 255).astype(np.uint8)
        bits = np.left_shift(np.int64(1), src[ci][o]).astype(np.int64)
        cam_mask[g] = np.bitwise_or.reduceat(bits, starts)
    cam_count = np.zeros(m, np.int64)
    for b in range(63):
        cam_count += (cam_mask >> b) & 1
    dyn_pt = np.isin(lab[ci], np.asarray(sorted(dynamic_ids), np.int64))
    gnd_pt = np.isin(lab[ci], np.asarray(sorted(ground_ids), np.int64))
    dynamic = np.bincount(cinv[dyn_pt], minlength=m) > 0
    all_ground = np.bincount(cinv[gnd_pt], minlength=m) == n_cam
    seen = n_cam > 0
    with np.errstate(invalid="ignore"):
        flat = (z_max - z_min) <= GROUND_FLAT_TOL_M
    ground = seen & all_ground & ~dynamic & flat
    label = _group_mode(cinv, lab[ci], m)
    hidden = ~seen & (n_mem > 0)
    return BevGrid(float(cell_m), keys, z_ground, z_min, z_max, rgb, label, n_cam, cam_mask, cam_count, seen, hidden,
                   dynamic, ground, point_cell)


@dataclass(frozen=True)
class FillCells:
    keys: np.ndarray
    z: np.ndarray
    rgb: np.ndarray
    label: np.ndarray
    donors: np.ndarray
    passes: int


def _empty_fill() -> FillCells:
    return FillCells(np.empty(0, np.int64), np.empty(0), np.empty((0, 3), np.uint8), np.empty(0, np.int32),
                     np.empty(0, np.int64), 0)


def fill_ground_holes(grid: BevGrid, *, passes: int = FILL_MAX_PASSES, min_donors: int = FILL_MIN_DONORS,
                      donor_dz_m: float = FILL_DONOR_DZ_M) -> FillCells:
    """Small ground holes only (see module doc). Deterministic: everything is keyed and sorted."""
    occ = grid.keys  # seen, hidden, dynamic, non-ground: every occupied cell (sorted)
    blocked = _dyn_blocked_keys(grid.keys[grid.dynamic])
    dk = grid.keys[grid.ground]
    dz = grid.z_ground[grid.ground]
    drgb = grid.rgb[grid.ground].astype(np.int64)
    dlab = grid.label[grid.ground].astype(np.int64)
    out_k, out_z, out_rgb, out_lab, out_n = [], [], [], [], []
    for _ in range(int(passes)):
        if dk.size == 0:
            break
        x, y = decode_keys(dk)
        ck = np.concatenate([cell_keys(x + ox, y + oy) for ox, oy in _NB8])
        di = np.tile(np.arange(dk.size), len(_NB8))
        allocc = np.unique(np.concatenate([occ] + out_k)) if out_k else occ
        free = ~_in_sorted(allocc, ck) & ~_in_sorted(blocked, ck)
        ck, di = ck[free], di[free]
        if ck.size == 0:
            break
        uk, inv = np.unique(ck, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.bincount(inv, minlength=uk.size)
        zmin = np.full(uk.size, np.inf)
        zmax = np.full(uk.size, -np.inf)
        np.minimum.at(zmin, inv, dz[di])
        np.maximum.at(zmax, inv, dz[di])
        o = np.lexsort((dz[di], inv))  # donor heights summed in a fixed (sorted) order: bitwise deterministic
        zsum = np.zeros(uk.size)
        np.add.at(zsum, inv[o], dz[di][o])
        acc = (cnt >= int(min_donors)) & ((zmax - zmin) <= donor_dz_m)
        if not acc.any():
            break
        csum = np.stack([np.bincount(inv, weights=drgb[di, k].astype(np.float64), minlength=uk.size) for k in range(3)], 1)
        lab = _group_mode(inv, dlab[di], uk.size)
        a = np.nonzero(acc)[0]
        nk = uk[a]
        nz = np.clip(zsum[a] / cnt[a], zmin[a], zmax[a])
        nrgb = np.clip(np.rint(csum[a] / cnt[a][:, None]), 0, 255).astype(np.uint8)
        out_k.append(nk)
        out_z.append(nz)
        out_rgb.append(nrgb)
        out_lab.append(lab[a])
        out_n.append(cnt[a])
        o2 = np.argsort(np.concatenate([dk, nk]), kind="stable")
        dk = np.concatenate([dk, nk])[o2]
        dz = np.concatenate([dz, nz])[o2]
        drgb = np.concatenate([drgb, nrgb.astype(np.int64)])[o2]
        dlab = np.concatenate([dlab, lab[a].astype(np.int64)])[o2]
    if not out_k:
        return _empty_fill()
    k = np.concatenate(out_k)
    o = np.argsort(k, kind="stable")
    return FillCells(k[o], np.concatenate(out_z)[o], np.concatenate(out_rgb)[o],
                     np.concatenate(out_lab)[o].astype(np.int32), np.concatenate(out_n)[o], len(out_k))


def camera_agreement(grid: BevGrid, pts, cols, source, *, only=None) -> dict:
    """Colour (max channel, 8-bit) / height (m) disagreement between cameras, over cells seen by >= 2 cameras.

    Per (cell, camera): mean colour, mean height. Per cell: max over channels of (max - min) across cameras; height max - min.
    only: optional bool mask over grid cells (e.g. grid.ground)."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    c = np.asarray(cols, np.uint8).reshape(-1, 3)
    src = np.asarray(source).reshape(-1).astype(np.int64)
    res = {"cells": 0, "color_p50": None, "color_p95": None, "height_p50": None, "height_p95": None}
    sel = (grid.point_cell >= 0) & (src >= 0)
    if only is not None and sel.any():
        sel &= np.asarray(only, bool)[np.maximum(grid.point_cell, 0)]
    if not sel.any():
        return res
    pc = grid.point_cell[sel]
    pair = pc * 64 + src[sel]
    up, inv = np.unique(pair, return_inverse=True)
    inv = inv.reshape(-1)
    n = np.bincount(inv, minlength=up.size).astype(np.float64)
    o = np.lexsort((p[sel, 0], p[sel, 1], p[sel, 2], inv))  # total order: the float sum never depends on the input order
    zsum = np.zeros(up.size)
    np.add.at(zsum, inv[o], p[sel, 2][o])
    zm = zsum / n
    cm = np.stack([np.bincount(inv, weights=c[sel, k].astype(np.float64), minlength=up.size) for k in range(3)], 1) / n[:, None]
    cell = up // 64
    starts = np.nonzero(np.r_[True, cell[1:] != cell[:-1]])[0]
    ncam = np.diff(np.append(starts, cell.size))
    multi = ncam >= 2
    if not multi.any():
        return res
    cd = (np.maximum.reduceat(cm, starts, axis=0) - np.minimum.reduceat(cm, starts, axis=0)).max(axis=1)[multi]
    hd = (np.maximum.reduceat(zm, starts) - np.minimum.reduceat(zm, starts))[multi]
    res.update({"cells": int(multi.sum()),
                "color_p50": float(np.percentile(cd, 50)), "color_p95": float(np.percentile(cd, 95)),
                "height_p50": float(np.percentile(hd, 50)), "height_p95": float(np.percentile(hd, 95))})
    return res


MEMORY_FILL_MAX_AGE_S: float = 10.0  # == rv_far_view.MEMORY_MAX_AGE_S (pinned by test); decision in prereg addendum 1 s3
MEM_MAX_VOXELS: int = 4_000_000
MEM_Z_BIN_M: float = 0.2
SRC_MEMFILL: int = -3
_MEM_IZ_LIM = 1 << 20


def _dyn_blocked_keys(dyn_keys: np.ndarray) -> np.ndarray:
    """Sorted unique keys of the 3x3 around every dynamic cell."""
    if dyn_keys.size == 0:
        return np.zeros(0, np.int64)
    dx, dy = decode_keys(dyn_keys)
    return np.unique(np.concatenate([cell_keys(dx + ox, dy + oy) for ox in (-1, 0, 1) for oy in (-1, 0, 1)]))


class BevMemory:
    """World-frame (z up) memory of earlier camera views: one voxel per (0.2 m cell, 0.2 m height bin), newest observation wins.

    Static only: dynamic-labelled points never enter, voxels in the 3x3 around any cell that is dynamic in an ingested frame are
    erased, and static points inside that 3x3 of the same frame are not stored. The held-out camera never enters (held_out_source).
    Everything is keyed and sorted: the result does not depend on the order of the input points.
    """

    def __init__(self, cell_m: float = BEV_CELL_M, max_age_s: float = MEMORY_FILL_MAX_AGE_S, max_voxels: int = MEM_MAX_VOXELS):
        if not (isinstance(cell_m, (int, float)) and math.isfinite(cell_m) and cell_m >= BEV_MIN_CELL_M):
            raise ValueError(f"cell_m must be finite and >= {BEV_MIN_CELL_M}, got {cell_m!r}")
        if not (math.isfinite(max_age_s) and max_age_s > 0):
            raise ValueError(f"max_age_s must be finite and > 0, got {max_age_s!r}")
        if int(max_voxels) < 1:
            raise ValueError("max_voxels must be >= 1")
        self.cell_m, self.max_age_s, self.max_voxels = float(cell_m), float(max_age_s), int(max_voxels)
        self._ck = np.empty(0, np.int64)
        self._iz = np.empty(0, np.int64)
        self._pos = np.empty((0, 3), np.float64)
        self._rgb = np.empty((0, 3), np.uint8)
        self._lab = np.empty(0, np.int32)
        self._t = np.empty(0, np.float64)

    def __len__(self) -> int:
        return int(self._ck.size)

    def _select(self, idx: np.ndarray) -> None:
        self._ck, self._iz, self._pos, self._rgb, self._lab, self._t = (
            self._ck[idx], self._iz[idx], self._pos[idx], self._rgb[idx], self._lab[idx], self._t[idx])

    def ingest(self, pts, cols, labels, source, t, *, dynamic_ids, held_out_source=None) -> None:
        """Add one tick of CAMERA points (source >= 0) seen at time t (s). pts are world-frame metres."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        p, c, lab, src = _validate(pts, cols, labels, source)
        if np.any(src < 0):
            raise ValueError("memory ingests camera points only (source >= 0)")
        with np.errstate(invalid="ignore"):
            keep = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= BEV_MAX_ABS_M)
        if held_out_source is not None:
            keep &= src != int(held_out_source)
        ki = np.nonzero(keep)[0]
        ck = cell_keys(np.floor(p[ki, 0] / self.cell_m).astype(np.int64), np.floor(p[ki, 1] / self.cell_m).astype(np.int64))
        isdyn = np.isin(lab[ki], np.asarray(sorted(dynamic_ids), np.int64))
        blocked = _dyn_blocked_keys(np.unique(ck[isdyn]))
        if blocked.size and self._ck.size:
            self._select(np.nonzero(~_in_sorted(blocked, self._ck))[0])
        use = ~isdyn & ~_in_sorted(blocked, ck)
        ki, ck = ki[use], ck[use]
        if ki.size:
            iz = np.clip(np.floor(p[ki, 2] / MEM_Z_BIN_M), -_MEM_IZ_LIM, _MEM_IZ_LIM).astype(np.int64)
            o = _voxel_point_order(p[ki], iz, ck)  # == lexsort((y, x, z, iz, ck)): voxel group, then a total order on the point
            gk, gz = ck[o], iz[o]
            first = np.r_[True, (gk[1:] != gk[:-1]) | (gz[1:] != gz[:-1])]
            starts = np.nonzero(first)[0]
            cnt = np.diff(np.append(starts, gk.size))
            gid = np.cumsum(first) - 1
            npos = np.add.reduceat(p[ki][o], starts, axis=0) / cnt[:, None]
            nrgb = np.clip(np.rint(np.add.reduceat(c[ki][o].astype(np.int64), starts, axis=0) / cnt[:, None]), 0, 255).astype(np.uint8)
            nlab = _group_mode(gid, lab[ki][o], starts.size)
            nck, niz = gk[starts], gz[starts]
            self._merge_new(nck, niz, npos, nrgb, nlab, t)
        if self._ck.size:
            self._select(np.nonzero(self._t >= t - self.max_age_s)[0])
        if self._ck.size > self.max_voxels:
            newest = np.argsort(self._t, kind="stable")[-self.max_voxels:]
            self._select(np.sort(newest))

    @staticmethod
    def _vkey(ck: np.ndarray, iz: np.ndarray) -> np.ndarray:
        k = np.empty(ck.size, dtype=[("ck", np.int64), ("iz", np.int64)])
        k["ck"], k["iz"] = ck, iz
        return k

    def _merge_new(self, nck, niz, npos, nrgb, nlab, t) -> None:
        """Merge this tick's voxels (sorted by (ck, iz), unique) into the store (sorted by (ck, iz), unique).

        Same winner as the full lexsort over (seq, t, iz, ck) that keeps the last row of each (ck, iz): the newer time wins, and on
        an equal time the new observation wins (seq 1 > seq 0)."""
        if self._ck.size == 0:
            self._ck, self._iz = nck.copy(), niz.copy()
            self._pos, self._rgb, self._lab = npos.copy(), nrgb.copy(), nlab.copy()
            self._t = np.full(nck.size, t)
            return
        ok, nk = self._vkey(self._ck, self._iz), self._vkey(nck, niz)
        pos = np.minimum(np.searchsorted(ok, nk), ok.size - 1)
        hit = ok[pos] == nk
        take_new = np.ones(nk.size, bool)
        matched_old = pos[hit]
        new_wins = t >= self._t[matched_old]
        take_new[hit] = new_wins
        drop_old = np.zeros(ok.size, bool)
        drop_old[matched_old[new_wins]] = True
        ko, kn = np.nonzero(~drop_old)[0], np.nonzero(take_new)[0]
        ck = np.concatenate([self._ck[ko], nck[kn]])
        iz = np.concatenate([self._iz[ko], niz[kn]])
        order = np.argsort(self._vkey(ck, iz), order=("ck", "iz"), kind="stable")
        self._ck, self._iz = ck[order], iz[order]
        self._pos = np.concatenate([self._pos[ko], npos[kn]])[order]
        self._rgb = np.concatenate([self._rgb[ko], nrgb[kn]])[order]
        self._lab = np.concatenate([self._lab[ko], nlab[kn]])[order]
        self._t = np.concatenate([self._t[ko], np.full(kn.size, t)])[order]

    def query(self, t_now):
        """(pts, rgb, labels, age_s) of every voxel with 0 <= t_now - t_seen <= max_age_s."""
        t_now = float(t_now)
        if not math.isfinite(t_now):
            raise ValueError(f"t_now must be finite, got {t_now!r}")
        age = t_now - self._t
        ok = (age >= 0.0) & (age <= self.max_age_s)
        return self._pos[ok], self._rgb[ok], self._lab[ok], age[ok]


@dataclass(frozen=True)
class DensifyResult:
    """Fill points (BEV / world frame) + the footprint for the kept input points (same order as the kept input)."""

    keep: np.ndarray  # bool over the input points: False only for the held-out camera
    foot: np.ndarray  # footprint for input[keep] (capped on covered ground cells, else unchanged)
    fill_pts: np.ndarray
    fill_cols: np.ndarray
    fill_foot: np.ndarray
    fill_labels: np.ndarray
    fill_source: np.ndarray
    mem_pts: np.ndarray
    mem_cols: np.ndarray
    mem_foot: np.ndarray
    mem_labels: np.ndarray
    mem_source: np.ndarray
    mem_age: np.ndarray
    grid: BevGrid
    fill: FillCells
    stats: dict = field(default_factory=dict)


def densify(pts, cols, foot, labels, source, *, ground_ids, dynamic_ids, memory=None, t_now=None, held_out_source=None,
            cell_m: float = BEV_CELL_M, cap_foot: bool = True, agreement: bool = True) -> DensifyResult:
    """Fuse the cameras (+ BevMemory) in the BEV and close small ground holes. pts in a z-up world frame.

    Order: camera points (kept as given) -> cells no camera sees now are drawn from memory (static, <= age cap, not next to a
    dynamic cell) -> invented fill, ground only, only into cells nobody drew. memory needs t_now (the tick time, s)."""
    p, c, lab, src = _validate(pts, cols, labels, source)
    f = np.asarray(foot, np.float64).reshape(-1)
    if f.shape[0] != p.shape[0]:
        raise ValueError(f"foot {f.shape} / pts {p.shape} mismatch")
    if np.any(src < 0):
        raise ValueError("memory points go in memory_pts, not in the camera cloud")
    keep = np.ones(p.shape[0], bool) if held_out_source is None else src != int(held_out_source)
    p, c, lab, src, f = p[keep], c[keep], lab[keep], src[keep], f[keep]
    if memory is None:
        mp, mc, ml, mage = np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0, np.int32), np.empty(0)
    elif t_now is None:
        raise ValueError("memory needs t_now")
    else:
        mp, mc, ml, mage = memory.query(t_now)
    nm = mp.shape[0]
    allp = np.concatenate([p, mp])
    allc = np.concatenate([c, mc])
    alll = np.concatenate([lab, ml.astype(np.int64)])
    alls = np.concatenate([src, np.full(nm, SRC_MEMORY, np.int64)])
    grid = build_bev(allp, allc, alll, alls, ground_ids=ground_ids, dynamic_ids=dynamic_ids, cell_m=cell_m)
    # memory-drawn voxels: in a cell no camera sees now and not within the 3x3 of a dynamic cell
    blocked_cell = _in_sorted(_dyn_blocked_keys(grid.keys[grid.dynamic]), grid.keys)
    mcell = grid.point_cell[p.shape[0]:]
    drawn = (mcell >= 0) & grid.hidden[np.maximum(mcell, 0)] & ~blocked_cell[np.maximum(mcell, 0)]
    fill = fill_ground_holes(grid)
    fx, fy = decode_keys(fill.keys)
    fill_pts = np.stack([(fx + 0.5) * grid.cell_m, (fy + 0.5) * grid.cell_m, fill.z], axis=1).astype(np.float64)
    fill_foot = np.full(fill.keys.size, FILL_FOOT_GAIN * grid.cell_m)
    foot_out = f.copy()
    n_capped = 0
    if cap_foot and grid.keys.size:
        cover = np.unique(np.concatenate([grid.keys[grid.ground], fill.keys]))
        gx, gy = decode_keys(grid.keys)
        closed = grid.ground.copy()
        for ox, oy in _NB4:
            closed &= _in_sorted(cover, cell_keys(gx + ox, gy + oy))
        pcell = grid.point_cell[: p.shape[0]]
        on = (pcell >= 0) & closed[np.maximum(pcell, 0)]
        cap = FOOT_CELL_GAIN * grid.cell_m
        with np.errstate(invalid="ignore"):
            hit = on & (foot_out > cap)
        foot_out[hit] = cap
        n_capped = int(hit.sum())
    mem_foot = np.full(int(drawn.sum()), FILL_FOOT_GAIN * grid.cell_m)
    stats = {"mem_points": int(drawn.sum()), "mem_cells_drawn": int(np.unique(mcell[drawn]).size), "cells": int(grid.keys.size), "cells_seen": int(grid.seen.sum()), "cells_hidden": int(grid.hidden.sum()),
             "cells_dynamic": int(grid.dynamic.sum()), "cells_ground": int(grid.ground.sum()),
             "cells_multi_cam": int((grid.cam_count >= 2).sum()), "fill_cells": int(fill.keys.size),
             "fill_passes": int(fill.passes), "foot_capped": n_capped}
    if agreement:
        stats["agree_all"] = camera_agreement(grid, allp, allc, alls)
        stats["agree_ground"] = camera_agreement(grid, allp, allc, alls, only=grid.ground)
    return DensifyResult(keep, foot_out, fill_pts, fill.rgb.copy(), fill_foot, fill.label.copy(),
                         np.full(fill.keys.size, SRC_FILL, np.int8), mp[drawn].copy(), mc[drawn].copy(), mem_foot,
                         ml[drawn].astype(np.int32), np.full(int(drawn.sum()), SRC_MEMFILL, np.int8), mage[drawn].copy(),
                         grid, fill, stats)
