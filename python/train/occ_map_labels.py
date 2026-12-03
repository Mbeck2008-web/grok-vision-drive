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

from python.perception.occ_geometry import DEFAULT_GRID, OccGrid, PinholeCam, backproject, pixel_rays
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
        zs = getattr(p, "z", None)
        z = np.array([np.nan if v is None else float(v) for v in zs]) if zs is not None else np.full(len(xy), np.nan)
        e = world_to_ego(np.concatenate([xy, np.nan_to_num(z, nan=float(ego_pos[2]))[:, None]], 1), ego_pos, ego_dir, ego_up)
        out.append(MapRoad(e[:, :2], float(p.width_m), None if np.isnan(z).all() else e[:, 2]))
    return out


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


def _seg_dist_nocap(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Like ``_seg_dist`` but a point counts only where it projects INSIDE a segment (no
    round end caps): a clipped piece ends square, never a width/2 cap past its last vertex."""
    best = np.full(pts.shape[0], np.inf)
    for i in range(0, a.shape[0], 64):
        aa, bb = a[i:i + 64], b[i:i + 64]
        d = bb - aa
        L2 = np.maximum((d ** 2).sum(-1), 1e-12)
        t = ((pts[:, None, :] - aa[None]) * d[None]).sum(-1) / L2[None]
        q = aa[None] + np.clip(t, 0.0, 1.0)[..., None] * d[None]
        dist = np.sqrt(((pts[:, None, :] - q) ** 2).sum(-1))
        dist = np.where((t >= 0.0) & (t <= 1.0), dist, np.inf)
        best = np.minimum(best, dist.min(1))
    return best


def _ground_layer(grid: OccGrid) -> np.ndarray:
    v = float(grid.voxel_m)
    nx, ny, _ = grid.shape
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return np.stack([grid.x_min + (ix.ravel() + 0.5) * v, grid.y_min + (iy.ravel() + 0.5) * v], 1), ix.ravel(), iy.ravel()


# A ground cell farther than this from a deck road's edge has no known surface height
# (the map has road z only on the road itself): with ``reach_m`` set it is UNKNOWN.
OTHER_REACH_M = 3.0


def deck_roads(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, ground_z: float = 0.2,
               z_bias_m: float = 0.0, band: tuple[float, float] | None = None) -> list[MapRoad]:
    """The pieces of ``roads`` that are on the car's deck: surface inside the ground layer's voxel.

    The ground layer is written at ``ground_z`` (the ego frame follows the car's
    pitch, so that is the car's own grade line). A road is on the deck where its
    surface (``z + z_bias_m``, linear between two vertices) is in that layer's voxel;
    each segment is clipped to that stretch and touching stretches are one piece. A
    road with no z, or a segment with a NaN end, is NOT evidence of ground at this
    height: dropped. Everything else (a descent / crest ahead, a stairwell, another
    deck) is not this layer.

    This is the idea of ``on_ego_deck`` (the car's grade line vs. the surface z)
    with the layer's voxel as the tolerance: a cell written at ``ground_z`` is wrong
    by at most one voxel, so no allowance (grade, 6 m cap) is granted. It writes no
    height: the one place for a better source (road-network centreline z, past-pose
    slope, #291's ``gt_geom`` helper) is its caller, ``occ_shards.map_deck_roads``.
    ``band=(lo, hi)``: a narrower surface band inside that voxel (``surface_deck_roads``).
    """
    gk = int(np.floor((ground_z - grid.z_min) / grid.voxel_m))
    lo = grid.z_min + gk * grid.voxel_m
    hi = lo + grid.voxel_m
    if band is not None:
        lo, hi = max(lo, float(band[0])), min(hi, float(band[1]))
    bias = float(z_bias_m)
    out: list[MapRoad] = []
    for r in roads:
        if r.z is None:
            continue
        xy, z = np.asarray(r.xy, np.float64), np.asarray(r.z, np.float64)
        if r.closed:  # a ring: walk it with its first vertex repeated, as an open run
            xy, z = np.concatenate([xy, xy[:1]]), np.concatenate([z, z[:1]])
        pts: list[np.ndarray] = []
        zs: list[float] = []
        end_full = False  # the open piece ends at its segment's end vertex (the next segment can join it)

        def flush() -> None:
            if len(pts) >= 2:
                out.append(MapRoad(np.asarray(pts), r.width_m, np.asarray(zs)))
            pts.clear()
            zs.clear()

        for k in range(xy.shape[0] - 1):
            za, zb = z[k] + bias, z[k + 1] + bias
            if not (np.isfinite(za) and np.isfinite(zb)):
                flush()
                end_full = False
                continue
            if za == zb:
                t0, t1 = (0.0, 1.0) if lo <= za < hi else (1.0, 0.0)
            else:
                ta, tb = (lo - za) / (zb - za), (hi - za) / (zb - za)
                t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
            if t1 <= t0:
                flush()
                end_full = False
                continue
            if not (end_full and t0 == 0.0):
                flush()
                pts.append(xy[k] + t0 * (xy[k + 1] - xy[k]))
                zs.append(z[k] + t0 * (z[k + 1] - z[k]))
            pts.append(xy[k] + t1 * (xy[k + 1] - xy[k]))
            zs.append(z[k] + t1 * (z[k + 1] - z[k]))
            end_full = t1 == 1.0
        flush()
    return out


def build_map_labels(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, ground_z: float = 0.2,
                     reach_m: float | None = None, caps: bool = True) -> MapLabels:
    """Ground-layer drivable / other + edge points (ego frame).

    ``reach_m=None``: the flat layer over the WHOLE grid (``roads`` are trusted to
    sit on it). ``reach_m=r``: only cells within ``r`` of a road's edge are written
    (drivable inside the road, other beside it); every other cell is UNKNOWN (not
    written, neither drivable nor other). Pass the on-deck pieces (``deck_roads``).
    ``caps=False``: a piece ends square at its end vertices (a clipped piece's surface is
    only known up to its ends; a round width/2 cap would run past them).
    """
    xy, ix, iy = _ground_layer(grid)
    gk = int(np.clip(np.floor((ground_z - grid.z_min) / grid.voxel_m), 0, grid.shape[2] - 1))
    drv = np.zeros(xy.shape[0], bool)
    known = np.ones(xy.shape[0], bool) if reach_m is None else np.zeros(xy.shape[0], bool)
    pad = 0.0 if reach_m is None else float(reach_m)
    for r in roads:
        a, b = _segments(r)
        lo = np.minimum(a, b).min(0) - r.width_m - pad
        hi = np.maximum(a, b).max(0) + r.width_m + pad
        near = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
        if near.any():
            idx = np.flatnonzero(near)
            d = _seg_dist(xy[idx], a, b) if caps else _seg_dist_nocap(xy[idx], a, b)
            drv[idx[d <= r.width_m / 2.0]] = True
            if reach_m is not None:
                known[idx[d <= r.width_m / 2.0 + pad]] = True
    keys = grid.key_of_cell(np.stack([ix, iy, np.full(ix.shape, gk)], 1))[known]
    cls = np.where(drv, DRIVABLE, OTHER).astype(np.uint8)[known]
    order = np.argsort(keys)
    return MapLabels(keys[order], cls[order], map_edges(roads, grid=grid), gk)


def map_edges(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, step: float = EDGE_STEP_M) -> list[np.ndarray]:
    """Road outlines in the grid, points inside another road's surface removed."""
    out = []
    for i, r in enumerate(roads):
        a, b = _segments(r)
        for side in (-1.0, 1.0):
            pts = []
            for p, q in zip(a, b):
                d = q - p
                L = float(np.hypot(*d))
                if L < 1e-6:
                    continue
                n = np.array([d[1], -d[0]]) / L  # right normal
                for t in np.arange(0.0, L, step):
                    pts.append(p + d * (t / L) + side * n * r.width_m / 2.0)
            if not pts:
                continue
            P = np.asarray(pts)
            keep = (P[:, 0] > grid.x_min) & (P[:, 0] < grid.x_max) & (P[:, 1] > grid.y_min) & (P[:, 1] < grid.y_max)
            for j, o in enumerate(roads):
                if j != i and keep.any():
                    oa, ob = _segments(o)
                    keep[keep] &= _seg_dist(P[keep], oa, ob) > o.width_m / 2.0 - 0.2
            if keep.sum() >= 2:
                out.append(P[keep])
    return out


def visible_keys(planes: Mapping[str, tuple[np.ndarray, Any]], cams: Mapping[str, PinholeCam], *,
                 grid: OccGrid = DEFAULT_GRID, stride: int = VIS_STRIDE) -> np.ndarray:
    """Sorted keys of every cell a camera ray crosses, up to and including its depth hit.

    Sky / far-plane pixels count as free rays to the grid edge. Only for the
    visible-vs-occluded metric split; the loss never sees this mask.
    """
    out: list[np.ndarray] = []
    step = float(grid.voxel_m) * 0.5
    for cid, (depth_cm, _sem) in planes.items():
        cam = cams[cid]
        d = np.asarray(depth_cm, dtype=np.float64)[::stride, ::stride] / 100.0
        vs, us = np.mgrid[0:depth_cm.shape[0]:stride, 0:depth_cm.shape[1]:stride]
        vs, us, d = vs.ravel(), us.ravel(), d.ravel()
        ok = d > 0.0
        d = np.where(d >= FAR_FRAC * cam.far_m, cam.far_m, d)
        hit = backproject(cam, d[ok], us[ok], vs[ok])
        o = np.asarray(cam.pos, dtype=np.float64)
        vec = hit - o
        dist = np.linalg.norm(vec, axis=1)
        unit = vec / np.maximum(dist, 1e-9)[:, None]
        n_max = int(np.ceil(dist.max() / step)) + 1 if dist.size else 0
        for c0 in range(0, unit.shape[0], 2048):
            u, dd = unit[c0:c0 + 2048], dist[c0:c0 + 2048]
            ts = np.arange(n_max) * step
            m = ts[None, :] <= dd[:, None] + step * 0.5
            pts = o + u[:, None, :] * np.minimum(ts[None, :], dd[:, None])[..., None]
            k = grid.keys_of(pts[m])
            out.append(np.unique(k[k >= 0]))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


# --- camera-consistency gate (#298 r3): the map ground layer never contradicts the sample's own depth ---
# Declared tolerances (not fitted to a clip):
SUPPORT_MIN_COLS = 4     # the sample's height offset needs this many road-in-layer columns; a road is contradicted by >= this many disagreeing ones
SUPPORT_FRAC = 0.8       # ... and then dropped only if fewer than this share of its evidence columns agree
SURF_TOL_M = 0.15        # unseen stretches only where the map surface stays this close to the camera-measured one
SURF_PCTL = 10           # a column's surface = the 10th percentile z of its non-vehicle hits (the lowest solid seen)


@dataclass
class CamSurface:
    """What this sample's own depth says about each ground column (ego frame, at the image)."""
    cols: np.ndarray   # sorted int64 column ids (ix * ny + iy) with a non-vehicle hit
    z: np.ndarray      # surface z per column (SURF_PCTL of its non-vehicle hits)
    road: np.ndarray   # bool: surface in the ground voxel AND the hits in that voxel are mostly road
    xy: np.ndarray     # (n, 2) column centres
    lo: float = 0.0    # the ground voxel's z bounds
    hi: float = 0.0
    free_cols: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # sorted columns a free ray crossed below hi
    free_z: np.ndarray = field(default_factory=lambda: np.zeros(0))               # lowest z a free ray reached in each


FREE_STRIDE = 2          # every 2nd label pixel also casts its free run (a gate, not a label)
FREE_STEP_M = 0.2        # free-run sample spacing in plan (half a voxel)


def _free_low(cam: PinholeCam, us: np.ndarray, vs: np.ndarray, dm: np.ndarray, grid: OccGrid, hi_z: float) -> np.ndarray:
    """(n, 2) [column id, z] samples of camera rays in FREE space (from the lens to FREE_MARGIN_M
    before the hit; sky / far rays to the grid edge) where the ray is below ``hi_z``: a ray that
    passes there proves there is no ground above that z in that column."""
    from python.train.occ_labels import FREE_MARGIN_M, _box_exit, _ego_clear

    ok = dm > 0.0
    if not ok.any():
        return np.zeros((0, 2))
    us, vs, dm = us[ok], vs[ok], dm[ok]
    rays = pixel_rays(cam, us, vs)
    o = np.asarray(cam.pos, np.float64)
    L = np.linalg.norm(rays, axis=1)
    hit = dm < FAR_FRAC * cam.far_m
    t_end = np.minimum(np.where(hit, dm - FREE_MARGIN_M / L, np.inf), _box_exit(o, rays, grid))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hi = np.where(rays[:, 2] < 0, (hi_z - o[2]) / rays[:, 2], np.inf)  # below hi_z from here on (descending rays)
    t0 = np.maximum(np.maximum(t_hi, cam.near_m), 0.0)
    sel = t_end > t0
    if not sel.any():
        return np.zeros((0, 2))
    rays, t0, t_end = rays[sel], t0[sel], t_end[sel]
    dt = FREE_STEP_M / np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-6)
    n = np.minimum(np.ceil((t_end - t0) / dt).astype(np.int64) + 1, 4096)
    ridx = np.repeat(np.arange(n.size), n)
    k = np.arange(ridx.size) - np.repeat(np.cumsum(n) - n, n)
    t = np.minimum(t0[ridx] + k * dt[ridx], t_end[ridx])
    pts = o + rays[ridx] * t[:, None]
    keep = grid.inside(pts) & ~_ego_clear(pts)
    pts = pts[keep]
    cell = grid.cell_of(pts)
    return np.stack([(cell[:, 0] * grid.shape[1] + cell[:, 1]).astype(np.float64), pts[:, 2]], 1)


def camera_surface(planes: Mapping[str, tuple[np.ndarray, Any]], cams: Mapping[str, PinholeCam], *,
                   sem_classes: Mapping[str, Any] | None = None, grid: OccGrid = DEFAULT_GRID,
                   ground_z: float = 0.2, stride: int | None = None) -> CamSurface:
    """Per ground column, the surface the label cameras' depth sees, with the pixel set
    ``build_occ_labels`` uses (same stride / centre offset / ego clear), so a "seen"
    column here is a column the camera labels have a hit in. Vehicles are not ground."""
    from python.train.occ_labels import OCC_CLASSES, PIXEL_STRIDE, _ego_clear, class_lut

    lut = class_lut(sem_classes)
    veh, drv = OCC_CLASSES.index("vehicle"), OCC_CLASSES.index("drivable")
    s = max(1, int(PIXEL_STRIDE if stride is None else stride))
    gk0 = int(np.clip(np.floor((ground_z - grid.z_min) / grid.voxel_m), 0, grid.shape[2] - 1))
    hi_z = grid.z_min + (gk0 + 1) * grid.voxel_m
    pts_l, cls_l, free_l = [], [], []
    for cid, (depth_cm, sem) in planes.items():
        cam = cams[cid]
        d = np.asarray(depth_cm)
        if (d.shape[1], d.shape[0]) != (cam.width, cam.height):
            cam = cam.scaled(max(d.shape))
        vs, us = np.mgrid[s // 2: d.shape[0]: s, s // 2: d.shape[1]: s]
        us, vs = us.reshape(-1), vs.reshape(-1)
        dm = d[vs, us].astype(np.float64) / 100.0
        hit = (dm > 0.0) & (dm < FAR_FRAC * cam.far_m)
        p = backproject(cam, dm[hit], us[hit], vs[hit])
        keep = grid.inside(p) & ~_ego_clear(p)
        c = lut[np.asarray(sem)[vs[hit], us[hit]]][keep] if sem is not None else np.zeros(int(keep.sum()), np.uint8)
        pts_l.append(p[keep])
        cls_l.append(c)
        fr = _free_low(cam, us[::FREE_STRIDE], vs[::FREE_STRIDE], dm[::FREE_STRIDE], grid, hi_z)
        if fr.size:
            free_l.append(fr)
    gk = int(np.clip(np.floor((ground_z - grid.z_min) / grid.voxel_m), 0, grid.shape[2] - 1))
    lo = grid.z_min + gk * grid.voxel_m
    hi = lo + grid.voxel_m
    if free_l:
        fr = np.concatenate(free_l)
        o = np.lexsort((fr[:, 1], fr[:, 0]))
        fc, fz = fr[o, 0].astype(np.int64), fr[o, 1]
        fcols, fst = np.unique(fc, return_index=True)
        fzmin = fz[fst]
    else:
        fcols, fzmin = np.zeros(0, np.int64), np.zeros(0)
    empty = CamSurface(np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool), np.zeros((0, 2)), lo, hi, fcols, fzmin)
    if not pts_l:
        return empty
    p, c = np.concatenate(pts_l), np.concatenate(cls_l)
    nv = c != veh
    p, c = p[nv], c[nv]
    if not p.shape[0]:
        return empty
    cell = grid.cell_of(p)
    col = cell[:, 0] * grid.shape[1] + cell[:, 1]
    o = np.lexsort((p[:, 2], col))
    col, z, c, iz = col[o], p[o, 2], c[o], cell[o, 2]
    u, st = np.unique(col, return_index=True)
    n = np.diff(np.r_[st, col.size])
    q = st + (SURF_PCTL / 100.0) * (n - 1)          # linear percentile on the sorted z of each column
    f = np.floor(q).astype(np.int64)
    zs = z[f] + (q - f) * (z[np.minimum(f + 1, st + n - 1)] - z[f])
    at = iz == gk
    n_at = np.add.reduceat(at.astype(np.int64), st)
    n_rd = np.add.reduceat((at & (c == drv)).astype(np.int64), st)
    road = (zs >= lo) & (zs < hi) & (n_at > 0) & (2 * n_rd >= n_at)
    v = float(grid.voxel_m)
    xy = np.stack([grid.x_min + (u // grid.shape[1] + 0.5) * v, grid.y_min + (u % grid.shape[1] + 0.5) * v], 1)
    return CamSurface(u.astype(np.int64), zs, road, xy, lo, hi, fcols, fzmin)


def _seg_nearest_z(pts: np.ndarray, xy: np.ndarray, z: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    """(distance, road z) of each point at its nearest centreline point (z linear along the segment)."""
    if closed:
        xy, z = np.concatenate([xy, xy[:1]]), np.concatenate([z, z[:1]])
    a, b, za, zb = xy[:-1], xy[1:], z[:-1], z[1:]
    best = np.full(pts.shape[0], np.inf)
    bz = np.full(pts.shape[0], np.nan)
    for i in range(0, a.shape[0], 64):
        aa, bb = a[i:i + 64], b[i:i + 64]
        d = bb - aa
        L2 = np.maximum((d ** 2).sum(-1), 1e-12)
        t = np.clip(((pts[:, None, :] - aa[None]) * d[None]).sum(-1) / L2[None], 0.0, 1.0)
        q = aa[None] + t[..., None] * d[None]
        dist = np.sqrt(((pts[:, None, :] - q) ** 2).sum(-1))
        j = dist.argmin(1)
        dj = dist[np.arange(pts.shape[0]), j]
        zj = za[i:i + 64][j] + t[np.arange(pts.shape[0]), j] * (zb[i:i + 64][j] - za[i:i + 64][j])
        better = dj < best
        best[better], bz[better] = dj[better], zj[better]
    return best, bz


def _in_road(xy: np.ndarray, r: MapRoad) -> np.ndarray:
    """Indices of the plan points ``xy`` inside road ``r`` (centre within width/2, no end caps)."""
    if not xy.shape[0]:
        return np.zeros(0, np.int64)
    a, b = _segments(r)
    lo = np.minimum(a, b).min(0) - r.width_m
    hi = np.maximum(a, b).max(0) + r.width_m
    idx = np.flatnonzero((xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1]))
    if not idx.size:
        return idx
    return idx[_seg_dist_nocap(xy[idx], a, b) <= r.width_m / 2.0]


def _col_xy(cols: np.ndarray, grid: OccGrid = DEFAULT_GRID) -> np.ndarray:
    v = float(grid.voxel_m)
    return np.stack([grid.x_min + (cols // grid.shape[1] + 0.5) * v, grid.y_min + (cols % grid.shape[1] + 0.5) * v], 1)


def _footprint(surf: CamSurface, r: MapRoad) -> np.ndarray:
    """Indices into ``surf`` of the camera-seen columns inside road ``r``."""
    return _in_road(surf.xy, r)


def _agree(surf: CamSurface, idx: np.ndarray, r: MapRoad, off: float) -> tuple[int, int, int]:
    """Over road ``r`` moved by ``off``: (agree, support, evidence).

    A camera-SEEN column of the road AGREES when its surface is within ``SURF_TOL_M`` of the
    map surface (z + off): on the layer, below it on a descent, above it on a climb. SUPPORT
    = agreeing columns that show road in the ground voxel. EVIDENCE = seen columns plus the
    unseen columns of the road where a FREE camera ray passed more than ``SURF_TOL_M`` below
    the map surface (a crest the map does not have: the ray went where the map says ground)."""
    xy, z = np.asarray(r.xy, np.float64), np.asarray(r.z, np.float64)
    n_ag = n_sup = 0
    if idx.size:
        _, rz = _seg_nearest_z(surf.xy[idx], xy, z, r.closed)
        ag = np.abs(surf.z[idx] - (rz + off)) <= SURF_TOL_M  # NaN map z never agrees
        n_ag, n_sup = int(ag.sum()), int((ag & surf.road[idx]).sum())
    n_contra = 0
    if surf.free_cols.size:
        fu = ~np.isin(surf.free_cols, surf.cols)
        fcols, fz = surf.free_cols[fu], surf.free_z[fu]
        fi = _in_road(_col_xy(fcols), r)
        if fi.size:
            _, fz_map = _seg_nearest_z(_col_xy(fcols[fi]), xy, z, r.closed)
            n_contra = int((fz[fi] < fz_map + off - SURF_TOL_M).sum())
    return n_ag, n_sup, int(idx.size) + n_contra


def _supported(n_agree: int, n_support: int, n_evidence: int) -> bool:
    """A road is dropped only when the image CONTRADICTS it: at least ``SUPPORT_MIN_COLS``
    evidence columns disagree and fewer than ``SUPPORT_FRAC`` of its evidence agrees. No
    evidence (never seen) is not a contradiction: its cells stay, hidden / out of view."""
    return n_evidence - n_agree < SUPPORT_MIN_COLS or n_agree >= SUPPORT_FRAC * n_evidence


def sample_offset(roads: Sequence[MapRoad], surf: CamSurface) -> tuple[float, float, int] | None:
    """THIS sample's map-height offset, from its own depth: (offset, surface z, columns) or None.

    Over every column where the camera sees road in the ground voxel inside a map road:
    ``offset`` = median(camera surface z - map z), ``surface z`` = median camera surface z.
    One value per sample (the dump's z is one surface; two roads that need different
    offsets are not both this deck). None with fewer than ``SUPPORT_MIN_COLS`` columns."""
    res, zs = [], []
    for r in roads:
        if r.z is None:
            continue
        idx = _footprint(surf, r)
        sup = idx[surf.road[idx]]
        if not sup.size:
            continue
        _, rz = _seg_nearest_z(surf.xy[sup], np.asarray(r.xy, np.float64), np.asarray(r.z, np.float64), r.closed)
        ok = np.isfinite(rz)
        res.append(surf.z[sup][ok] - rz[ok])
        zs.append(surf.z[sup][ok])
    n = int(sum(x.size for x in res))
    if n < SUPPORT_MIN_COLS:
        return None
    return float(np.median(np.concatenate(res))), float(np.median(np.concatenate(zs))), n


def surface_deck_roads(roads: Sequence[MapRoad], surf: CamSurface, *, grid: OccGrid = DEFAULT_GRID,
                       ground_z: float = 0.2) -> list[MapRoad]:
    """On-deck road pieces whose height comes from THIS sample's camera surface, not a constant.

    The map z is moved by the sample's own offset (``sample_offset``). A seen column of a
    road AGREES when its camera surface is within ``SURF_TOL_M`` of the moved map surface.
    A road is dropped only where the image CONTRADICTS it (``_supported``: >= ``SUPPORT_MIN_COLS``
    evidence columns disagree and < ``SUPPORT_FRAC`` agree: wrong deck, wall top, a crest
    the map does not have). The moved road is clipped (``deck_roads``) to the band
    ``s +- SURF_TOL_M`` (s = the camera-measured surface) inside the voxel (the deck / z
    selection), and each piece is checked for contradiction again. A road never seen is
    kept (its cells are hidden / out of view, ``map_visibility``). No z: dropped. No
    measurable offset in the sample (< ``SUPPORT_MIN_COLS`` road-in-layer columns): no
    roads (the height is unknown)."""
    got = sample_offset(roads, surf)
    if got is None:
        return []
    off, s0, _ = got
    out: list[MapRoad] = []
    for r in roads:
        if r.z is None or not _supported(*_agree(surf, _footprint(surf, r), r, off)):
            continue
        moved = MapRoad(np.asarray(r.xy, np.float64), r.width_m, np.asarray(r.z, np.float64) + off, r.closed)
        for piece in deck_roads([moved], grid=grid, ground_z=ground_z, band=(s0 - SURF_TOL_M, s0 + SURF_TOL_M)):
            if _supported(*_agree(surf, _footprint(surf, piece), piece, 0.0)):
                out.append(piece)
    return out


def map_visibility(ml: MapLabels, planes: Mapping[str, tuple[np.ndarray, Any]], cams: Mapping[str, PinholeCam], *,
                   grid: OccGrid = DEFAULT_GRID) -> tuple[MapLabels, np.ndarray]:
    """Per-ray visibility of each map ground cell; drops only cells the depth CONTRADICTS.

    Each cell is probed at its floor (voxel bottom), centre and top by every label camera
    (``occ_labels.ray_state``):

    * floor FREE (a ray passed below the claimed ground, no ray ended in the cell): the cell
      is air, the map is contradicted there -> dropped (UNKNOWN);
    * a ray ENDS in the cell (any probe HIT): seen, ``hid`` 0 (``merge_targets`` keeps the
      camera's own label wherever the camera labelled the cell);
    * else beyond some ray's first hit (any probe BEHIND): hidden, ``hid`` 1, map label kept;
    * else in no label camera's view: out_of_view, ``hid`` 2, map label kept.
    No camera support is NOT a reason to drop: it is what hidden / out_of_view mean."""
    from python.train.occ_labels import HID_HIDDEN, HID_OUT_OF_VIEW, HID_SEEN, RAY_BEHIND, RAY_FREE, RAY_HIT, ray_state

    keys = np.asarray(ml.keys, np.int64)
    if not keys.size:
        return ml, np.zeros(0, np.uint8)
    c = grid.centers_of_keys(keys)
    h = 0.5 * grid.voxel_m - 0.02
    st = [ray_state(c + np.array([0.0, 0.0, dz]), keys, planes, cams, grid=grid) for dz in (-h, 0.0, h)]
    seen = np.any([x == RAY_HIT for x in st], axis=0)
    contra = (st[0] == RAY_FREE) & ~seen
    behind = np.any([x == RAY_BEHIND for x in st], axis=0)
    hid = np.where(seen, HID_SEEN, np.where(behind, HID_HIDDEN, HID_OUT_OF_VIEW)).astype(np.uint8)
    keep = ~contra
    return MapLabels(keys[keep], ml.cls[keep], ml.edges, ml.ground_k), hid[keep]


def merge_targets_hid(cam_keys: np.ndarray, cam_cls: np.ndarray, cam_hid: np.ndarray, ml: MapLabels,
                      ml_hid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``merge_targets`` carrying the per-key ``hid`` (camera cells keep theirs)."""
    cam_keys = np.asarray(cam_keys, np.int64)
    mk = ~np.isin(ml.keys, cam_keys)
    keys = np.concatenate([cam_keys, ml.keys[mk]])
    cls = np.concatenate([np.asarray(cam_cls, np.uint8), ml.cls[mk]])
    hid = np.concatenate([np.asarray(cam_hid, np.uint8), np.asarray(ml_hid, np.uint8)[mk]])
    o = np.argsort(keys, kind="stable")
    return keys[o], cls[o], hid[o]


def merge_targets(cam_keys: np.ndarray, cam_cls: np.ndarray, ml: MapLabels) -> tuple[np.ndarray, np.ndarray]:
    """Camera hits + map ground layer. The camera wins: every camera-labelled cell keeps
    its camera class (road, other or vehicle); the map adds only cells the camera did
    not label. The map never turns a camera cell into another class (#298 r2 Fix 2)."""
    cam_keys = np.asarray(cam_keys, np.int64)
    cam_cls = np.asarray(cam_cls, np.uint8)
    mk = ~np.isin(ml.keys, cam_keys)
    keys = np.concatenate([cam_keys, ml.keys[mk]])
    cls = np.concatenate([cam_cls, ml.cls[mk]])
    o = np.argsort(keys, kind="stable")
    return keys[o], cls[o]
