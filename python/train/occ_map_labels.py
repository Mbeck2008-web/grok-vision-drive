"""Full-region road targets from map GT + camera-ray visibility (training only).

Camera depth+sem labels (``occ_labels``) only cover what a camera ray hit.
For predicting unseen road structure (occluded intersection legs, the back of
a roundabout, corners behind cars and buildings) the ground layer is labelled
from the map instead, over the WHOLE grid, not masked to visible pixels:

* map source: the recorder's road dump (``E:\\GVD_data\\roads\\<map>.json.gz``
  via ``road_dump.load_road_dump`` -> ``RoadPoly`` centerline + width + z)
  and the ego pose row of the tick (``state.jsonl``), both sim truth, so this
  module is a training-label module and is unreachable from the runtime
  (``test_occ_runtime_imports``);
* ``drivable``: ground-layer cells whose centre is within width/2 of a road
  centerline; ``other``: every other ground-layer cell of the grid;
* ``edges``: road outlines (centerline offset by +-width/2, 0.4 m spacing),
  points that fall inside another road's surface dropped (junction mouths);
* ``visible``: sparse keys of every cell a camera ray crosses up to and
  including its depth hit (8 cams, pixel stride), used ONLY to split the
  metrics into visible / occluded, never to mask the loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from python.perception.occ_geometry import DEFAULT_GRID, OccGrid, PinholeCam, backproject
from python.train.occ_labels import FAR_FRAC, world_to_ego

DRIVABLE, OTHER = 1, 0
EDGE_STEP_M = 0.4
VIS_STRIDE = 4


@dataclass
class MapRoad:
    """One road in the ego frame: centerline (N,2), width, surface z (N,) or None."""
    xy: np.ndarray
    width_m: float
    z: np.ndarray | None = None
    closed: bool = False


@dataclass
class MapLabels:
    keys: np.ndarray            # int64 sorted ground-layer keys (whole grid)
    cls: np.ndarray             # uint8 per key: 1 drivable, 0 other
    edges: list[np.ndarray] = field(default_factory=list)   # (M,2) ego-frame edge points per outline
    ground_k: int = 0

    @property
    def drivable_keys(self) -> np.ndarray:
        return self.keys[self.cls == DRIVABLE]


def roads_to_ego(polys: Sequence[Any], ego_pos: Sequence[float], ego_dir: Sequence[float],
                 ego_up: Sequence[float] | None = None) -> list[MapRoad]:
    """``RoadPoly`` (world) -> ``MapRoad`` (ego frame). Missing z -> None."""
    out = []
    for p in polys:
        xy = np.asarray(p.xy, dtype=np.float64).reshape(-1, 2)
        if xy.shape[0] < 2:
            continue
        try:
            width = float(p.width_m)
        except (TypeError, ValueError, AttributeError, OverflowError):
            continue  # missing / non-numeric width: no road surface, dropped not guessed
        zs = getattr(p, "z", None)
        z = np.array([np.nan if v is None else float(v) for v in zs]) if zs is not None else np.full(len(xy), np.nan)
        e = world_to_ego(np.concatenate([xy, np.nan_to_num(z, nan=float(ego_pos[2]))[:, None]], 1), ego_pos, ego_dir, ego_up)
        out.append(MapRoad(e[:, :2], width, None if np.isnan(z).all() else e[:, 2]))
    return out


def _valid_width(r: MapRoad) -> bool:
    """A road with a non-finite or non-positive width has no surface: it labels nothing
    and must not erase other roads' outlines (``dist > nan`` is False for every point)."""
    try:
        w = float(r.width_m)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.isfinite(w) and w > 0.0)


def _segments(r: MapRoad) -> tuple[np.ndarray, np.ndarray]:
    a = r.xy
    if r.closed:
        return a, np.roll(a, -1, axis=0)
    return a[:-1], a[1:]


def _seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,) distance from pts (N,2) to the polyline segments a->b (S,2), min over segments (chunked)."""
    best = np.full(pts.shape[0], np.inf)
    for i in range(0, a.shape[0], 64):
        aa, bb = a[i:i + 64], b[i:i + 64]
        d = bb - aa
        L2 = np.maximum((d ** 2).sum(-1), 1e-12)
        t = np.clip(((pts[:, None, :] - aa[None]) * d[None]).sum(-1) / L2[None], 0.0, 1.0)
        q = aa[None] + t[..., None] * d[None]
        best = np.minimum(best, np.sqrt(((pts[:, None, :] - q) ** 2).sum(-1)).min(1))
    return best


def _ground_layer(grid: OccGrid) -> np.ndarray:
    v = float(grid.voxel_m)
    nx, ny, _ = grid.shape
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return np.stack([grid.x_min + (ix.ravel() + 0.5) * v, grid.y_min + (iy.ravel() + 0.5) * v], 1), ix.ravel(), iy.ravel()


def build_map_labels(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, ground_z: float = 0.2) -> MapLabels:
    """Ground-layer drivable / other over the whole grid + edge points (ego frame)."""
    xy, ix, iy = _ground_layer(grid)
    gz = float(ground_z) if np.isfinite(ground_z) else 0.2  # unknown ground z -> default layer
    gk = int(np.clip(np.floor((gz - grid.z_min) / grid.voxel_m), 0, grid.shape[2] - 1))
    drv = np.zeros(xy.shape[0], bool)
    roads = [r for r in roads if _valid_width(r)]
    for r in roads:
        a, b = _segments(r)
        if a.shape[0] == 0:
            continue
        ok_seg = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if not np.any(ok_seg):
            continue
        a, b = a[ok_seg], b[ok_seg]
        lo = np.minimum(a, b).min(0) - r.width_m
        hi = np.maximum(a, b).max(0) + r.width_m
        near = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
        if near.any():
            idx = np.flatnonzero(near)
            drv[idx[_seg_dist(xy[idx], a, b) <= r.width_m / 2.0]] = True
    keys = grid.key_of_cell(np.stack([ix, iy, np.full(ix.shape, gk)], 1))
    order = np.argsort(keys)
    return MapLabels(keys[order], np.where(drv, DRIVABLE, OTHER).astype(np.uint8)[order], map_edges(roads, grid=grid), gk)


def map_edges(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, step: float = EDGE_STEP_M) -> list[np.ndarray]:
    """Road outlines in the grid, points inside another road's surface removed."""
    out = []
    roads = [r for r in roads if _valid_width(r)]
    for i, r in enumerate(roads):
        a, b = _segments(r)
        for side in (-1.0, 1.0):
            pts = []
            for p, q in zip(a, b):
                with np.errstate(over="ignore", invalid="ignore"):
                    d = q - p
                    L = float(np.hypot(*d))
                if not np.isfinite(L) or L < 1e-6:
                    continue
                n = np.array([d[1], -d[0]]) / L  # right normal
                with np.errstate(over="ignore", invalid="ignore"):
                    off = side * n * r.width_m / 2.0
                    p0s = p + off
                if not (np.isfinite(off).all() and np.isfinite(p0s).all()):
                    continue  # outline offset overflowed to inf: nothing of it is in the grid
                # Only samples k*step whose offset point can land inside the grid are generated
                # (same k*step positions as before). Without this, a segment 1e7 m long spent
                # minutes in this Python loop building points the grid test then dropped.
                # The offset point is p0 + u*dd with u = t/L in [0, 1], so the slab bounds are
                # solved for the normalised u first and clamped to [0, 1] before scaling by
                # L / step. The u-interval itself is overflow-free, but scaling it back by L and
                # dividing by step can still overflow for L beyond ~1e308 * step.
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    n_steps = np.ceil(L / step)
                k_lo = 0
                # last k with k*step < L (arange); None = L / step overflowed, so no finite k cap
                k_hi = int(n_steps) - 1 if np.isfinite(n_steps) else None
                for p0, dd, lo, hi in (
                    (p0s[0], d[0], grid.x_min - 1e-6, grid.x_max + 1e-6),
                    (p0s[1], d[1], grid.y_min - 1e-6, grid.y_max + 1e-6),
                ):
                    if abs(dd) < 1e-12:
                        if not (lo <= p0 + dd <= hi):
                            k_lo, k_hi = 1, 0
                        continue
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        ua, ub = (lo - p0) / dd, (hi - p0) / dd
                    ua, ub = min(ua, ub), max(ua, ub)
                    if not (ub >= 0.0 and ua <= 1.0):  # slab misses the segment (NaN bounds too)
                        k_lo, k_hi = 1, 0
                        continue
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        ka = np.ceil(max(ua, 0.0) * L / step - 1e-9)
                        kb = np.floor(min(ub, 1.0) * L / step + 1e-9)
                    if not (np.isfinite(ka) and np.isfinite(kb)):
                        # slab bounds at a distance no finite k*step can index: nothing to emit
                        k_lo, k_hi = 1, 0
                        continue
                    k_lo = max(k_lo, int(ka))
                    k_hi = int(kb) if k_hi is None else min(k_hi, int(kb))
                k_lo = max(k_lo, 0)
                if k_hi is None or k_hi < k_lo:
                    continue
                ts = np.arange(k_lo, k_hi + 1, dtype=np.float64) * step
                seg = p + (ts / L)[:, None] * d + off
                seg = seg[(seg[:, 0] > grid.x_min) & (seg[:, 0] < grid.x_max)
                          & (seg[:, 1] > grid.y_min) & (seg[:, 1] < grid.y_max)]
                if len(seg):
                    pts.append(seg)
            if not pts:
                continue
            P = np.concatenate(pts)
            keep = (P[:, 0] > grid.x_min) & (P[:, 0] < grid.x_max) & (P[:, 1] > grid.y_min) & (P[:, 1] < grid.y_max)
            for j, o in enumerate(roads):
                if j != i and keep.any():
                    oa, ob = _segments(o)
                    if oa.shape[0] == 0:
                        continue
                    ok_o = np.isfinite(oa).all(axis=1) & np.isfinite(ob).all(axis=1)
                    if not np.any(ok_o):
                        continue
                    keep[keep] &= _seg_dist(P[keep], oa[ok_o], ob[ok_o]) > o.width_m / 2.0 - 0.2
            if keep.sum() >= 2:
                out.append(P[keep])
    return out


def _box_samples(o: np.ndarray, unit: np.ndarray, dist: np.ndarray, grid: OccGrid, step: float,
                 n_pts: np.ndarray, margin_m: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """First and last sample index (inclusive) per ray that can lie inside the grid box.

    Slab test of the ray ``o + t * unit`` against the box widened by ``margin_m``, t in
    [0, dist]. Conservative: the exact inside test still runs on the points.
    """
    lo, hi = np.asarray(grid.lo, np.float64) - margin_m, np.asarray(grid.hi, np.float64) + margin_m
    t_in = np.zeros(unit.shape[0])
    t_out = dist.astype(np.float64).copy()
    for a in range(3):
        ua = unit[:, a]
        par = np.abs(ua) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo[a] - o[a]) / ua, (hi[a] - o[a]) / ua
        t_in = np.maximum(t_in, np.where(par, -np.inf, np.minimum(t1, t2)))
        t_out = np.minimum(t_out, np.where(par, np.inf, np.maximum(t1, t2)))
        miss = par & ((o[a] < lo[a]) | (o[a] >= hi[a]))
        t_out = np.where(miss, -np.inf, t_out)
    ok = t_out >= t_in
    k_lo = np.floor((np.where(ok, t_in, 0.0) - margin_m) / step).astype(np.int64)
    k_hi = np.ceil((np.where(ok, t_out, -1.0) + margin_m) / step).astype(np.int64)
    k_lo = np.maximum(k_lo, 0)
    k_hi = np.minimum(k_hi, n_pts - 1)
    return k_lo, np.where(ok, k_hi, -1)


def visible_keys(planes: Mapping[str, tuple[np.ndarray, Any]], cams: Mapping[str, PinholeCam], *,
                 grid: OccGrid = DEFAULT_GRID, stride: int = VIS_STRIDE, radial: bool = False) -> np.ndarray:
    """Sorted keys of every cell a camera ray crosses, up to and including its depth hit.

    Sky / far-plane pixels count as free rays to the grid edge. Only for the
    visible-vs-occluded metric split; the loss never sees this mask.
    """
    out: list[np.ndarray] = []
    step = float(grid.voxel_m) * 0.5
    grid_diag = float(np.linalg.norm(grid.hi - grid.lo)) + step
    for cid, (depth_cm, _sem) in planes.items():
        cam = cams[cid]
        raw = np.asarray(depth_cm)
        if (raw.shape[1], raw.shape[0]) != (cam.width, cam.height):
            cam = cam.scaled(max(raw.shape))
        sub = raw[::stride, ::stride]
        d = sub.astype(np.float64) / 100.0
        vs, us = np.mgrid[0:raw.shape[0]:stride, 0:raw.shape[1]:stride]
        vs, us, d, sub_flat = vs.ravel(), us.ravel(), d.ravel(), sub.ravel()
        ok = np.isfinite(d) & (d > 0.0)
        if raw.dtype == np.uint16:
            eff_far = min(float(cam.far_m), 655.35)
            d = np.where((sub_flat >= 65535) | (d >= FAR_FRAC * eff_far), cam.far_m, d)
        else:
            d = np.where(d >= FAR_FRAC * float(cam.far_m), cam.far_m, d)
        if not np.any(ok):
            continue
        hit = backproject(cam, d[ok], us[ok], vs[ok], radial=radial)
        o = np.asarray(cam.pos, dtype=np.float64)
        vec = hit - o
        dist = np.minimum(np.linalg.norm(vec, axis=1), grid_diag)
        unit = vec / np.maximum(np.linalg.norm(vec, axis=1), 1e-9)[:, None]
        n_max = int(np.ceil(dist.max() / step)) + 1 if dist.size else 0
        ts = np.arange(n_max) * step
        # Samples per ray: the prefix of ``ts`` with ts <= dist + step / 2, and of those only
        # the stretch where the ray is inside the grid box (+ a margin much wider than float
        # error): a point outside the box has key -1 and is dropped below anyway. Only the
        # samples that can matter are built; a dense rays x n_max block is mostly masked or
        # far outside the box.
        n_pts = np.searchsorted(ts, dist + step * 0.5, side="right")
        k_lo, k_hi = _box_samples(o, unit, dist, grid, step, n_pts)
        cnt_all = np.maximum(k_hi - k_lo + 1, 0)
        for c0 in range(0, unit.shape[0], 2048):
            u, dd, cnt = unit[c0:c0 + 2048], dist[c0:c0 + 2048], cnt_all[c0:c0 + 2048]
            ray = np.repeat(np.arange(cnt.size), cnt)
            kk = k_lo[c0:c0 + 2048][ray] + np.arange(ray.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            pts = o + u[ray] * np.minimum(ts[kk], dd[ray])[:, None]
            k = grid.keys_of(pts)
            out.append(np.unique(k[k >= 0]))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def merge_targets(cam_keys: np.ndarray, cam_cls: np.ndarray, ml: MapLabels) -> tuple[np.ndarray, np.ndarray]:
    """Camera hits + map ground layer over the whole grid. On the ground layer the
    map class wins, except a vehicle cell (traffic box / vehicle hit) stays vehicle."""
    from python.train.occ_labels import OCC_CLASSES

    veh = OCC_CLASSES.index("vehicle")
    cam_keys = np.asarray(cam_keys, np.int64)
    cam_cls = np.asarray(cam_cls, np.uint8)
    keep = ~np.isin(cam_keys, ml.keys) | (cam_cls == veh)
    mk = ~np.isin(ml.keys, cam_keys[cam_cls == veh])
    keys = np.concatenate([cam_keys[keep], ml.keys[mk]])
    cls = np.concatenate([cam_cls[keep], ml.cls[mk]])
    o = np.argsort(keys)
    return keys[o], cls[o]
