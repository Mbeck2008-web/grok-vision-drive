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
  centerline on the car's deck (``deck_roads``: a spiral lap, a road stacked
  over / under the car and a garage level within DECK_STACK_M of the car's
  lanes add no drivable cell); ``other``:
  every other ground-layer cell of the grid;
* ``edges``: road outlines (centerline offset by +-width/2, 0.4 m spacing),
  points that fall inside another road's surface dropped (junction mouths);
* ``visible``: sparse keys of every cell a camera ray crosses up to and
  including its depth hit (8 cams, pixel stride), used ONLY to split the
  metrics into visible / occluded, never to mask the loss.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from python.debug.gt_geom import DECK_DZ_M, ego_ground_z, same_deck
from python.perception.occ_geometry import DEFAULT_GRID, OccGrid, PinholeCam, backproject
from python.train.occ_labels import FAR_FRAC, world_to_ego

DRIVABLE, OTHER = 1, 0
EDGE_STEP_M = 0.4
VIS_STRIDE = 4
# Deck filter, ego frame (ref node at z 0, ground at gt_geom.ego_ground_z(0.0)):
DECK_SEED_M = 12.0  # roads this close to the car in plan can be its own road (gt_geom.OFF_NETWORK_M)
DECK_JOIN_M = 4.0   # road ends this close meet (junction_grade.MERGE_M), past the joined road's half width
# A road off the car's deck (not same_deck) by more than this per plan metre from
# the car is never walked: no road climbs that steeply to it (drivable nav grade
# p99 24.8% wcusa, 53.6% east_coast_usa; signal_labels.SIGNAL_GRADE_MAX). Cuts the
# garage level 2.95 m under the car 3.6 m away (audit M2); keeps clip005's 22-29%
# hill road (+1.76 m at 8.2 m).
DECK_GRADE_MAX = 0.5
DECK_STACK_STEP_M = 1.0    # kept surfaces are compared every this many metres along the road
# Another road on the car's deck this close in plan and >= DECK_DZ_M apart in z: stacked.
# Real hill junctions put such pairs at <= 0.33 m per plan metre (clip000/003/005/015/028,
# notes/audit/slope.py), i.e. >= 4.5 m apart for 1.5 m: 4.0 m never fires on them.
DECK_STACK_M = 4.0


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
    """``RoadPoly`` (world) -> ``MapRoad`` (ego frame). Missing z -> None.

    Ego x or y not finite: no roads (nothing can be placed). Ego z not finite:
    every road takes the missing-z path (plan only, z None), never NaN points.
    """
    pos = np.asarray(ego_pos, dtype=np.float64).ravel()
    if pos.size < 3 or not np.isfinite(pos[:2]).all():
        return []
    ego_z_ok = bool(np.isfinite(pos[2]))
    if not ego_z_ok:
        ego_pos = [float(pos[0]), float(pos[1]), 0.0]
    out = []
    for p in polys:
        xy = np.asarray(p.xy, dtype=np.float64).reshape(-1, 2)
        if xy.shape[0] < 2:
            continue
        zs = getattr(p, "z", None)
        z = np.array([np.nan if v is None else float(v) for v in zs]) if zs is not None else np.full(len(xy), np.nan)
        if not ego_z_ok:
            z = np.full(len(xy), np.nan)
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


def _ground_layer(grid: OccGrid) -> np.ndarray:
    v = float(grid.voxel_m)
    nx, ny, _ = grid.shape
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return np.stack([grid.x_min + (ix.ravel() + 0.5) * v, grid.y_min + (iy.ravel() + 0.5) * v], 1), ix.ravel(), iy.ravel()


def _pt_seg(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plan distance from points ``p`` (M,3) to segments ``a``->``b`` (M,3), and the segment z at the foot."""
    d = b[:, :2] - a[:, :2]
    l2 = np.maximum((d ** 2).sum(1), 1e-12)
    t = np.clip(((p[:, :2] - a[:, :2]) * d).sum(1) / l2, 0.0, 1.0)
    foot = a[:, :2] + t[:, None] * d
    return np.hypot(*(p[:, :2] - foot).T), a[:, 2] + t * (b[:, 2] - a[:, 2])


def _deck_walk(
    a: np.ndarray,
    b: np.ndarray,
    origin_xy: tuple[float, float],
    deck: float | None,
    *,
    seed_m: float,
    join_m: float,
    budget_m: float,
    half_w: np.ndarray | None = None,
    grade_max: float | None = None,
) -> np.ndarray:
    """Segments (``a``->``b``, (N,3) xyz) on the car's deck by along-surface continuity.

    Seeds: segments within ``seed_m`` of the car in plan whose height at the
    plan foot is ``gt_geom.same_deck`` with ``deck``. Two segments touch when
    an end of one is within ``join_m`` in plan of the other and on one deck
    with it there (``|dz| < DECK_DZ_M``, same_deck vectorised). A touching
    segment joins when one of its ends is reached within ``budget_m`` (plan
    metres, straight hops from the car); a segment on the car's level at both
    ends (|dz| < DECK_DZ_M) joins when it touches and lies within ``budget_m``
    of the car in plan (no path-cost cut for same-level roads). ``half_w`` (per segment) widens the
    join to ``join_m`` past the half width of the road an end lands on (a 19 m
    lot whose end node stops at the through road's kerb). A segment whose
    height at the plan foot is not same_deck with ``deck`` and more than
    ``grade_max`` x its plan distance off it is never walked (a garage level
    or ramp 3 m under / over the car beside it). Grade adds nothing (a road's
    next segment starts where it ends); a deck stacked 3 m over the car never
    touches the car's road, but a ramp can climb to it within the budget
    (``deck_roads`` then drops the stacked surface). ``deck`` None keeps every segment (2-D);
    an end without z touches in plan only.
    """
    n = len(a)
    if deck is None or n == 0:
        return np.ones(n, dtype=bool)
    hw = np.zeros(n) if half_w is None else np.asarray(half_w, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    o = np.asarray([float(origin_xy[0]), float(origin_xy[1]), 0.0])
    dist0, zfoot = _pt_seg(np.repeat(o[None], n, 0), a, b)
    d = b[:, :2] - a[:, :2]
    t0 = np.clip(((o[:2] - a[:, :2]) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-12), 0.0, 1.0)
    foot = np.concatenate([a[:, :2] + t0[:, None] * d, zfoot[:, None]], 1)
    ends = np.stack([a, b], 1)  # (N, 2, 3)
    lo, hi = np.minimum(a[:, :2], b[:, :2]), np.maximum(a[:, :2], b[:, :2])
    reach = join_m + float(hw.max())  # no join past this in plan from a segment's box
    # cost to reach each end: along the seed segment from the foot, else straight hops
    cost = np.full((n, 2), np.inf)
    kept = np.zeros(n, dtype=bool)
    seed = (dist0 <= seed_m) & np.asarray([not math.isfinite(z) or same_deck(float(z), deck) for z in zfoot], bool)
    heap: list[tuple[float, int]] = []
    for i in np.flatnonzero(seed):
        cost[i] = np.hypot(*(ends[i, :, :2] - o[:2]).T)
        kept[i] = True
        heapq.heappush(heap, (float(dist0[i]), int(i)))
    # every cost is a sum of straight hops from the car, so a segment farther
    # than the budget in plan can never be reached: leave it out of the walk
    done = dist0 > budget_m
    # on the car's level at both ends: the budget is plan distance from the car only
    # (audit M4: path cost over a long segment flipped a same-level road in / out per tick)
    level = np.asarray([all(not math.isfinite(z) or abs(z - deck) < DECK_DZ_M for z in (za, zb))
                        for za, zb in zip(a[:, 2], b[:, 2])], bool)
    if grade_max is not None:
        done |= np.asarray([math.isfinite(z) and not same_deck(float(z), deck) and abs(z - deck) > grade_max * d0
                            for z, d0 in zip(zfoot, dist0)], bool)
    while heap:
        c, i = heapq.heappop(heap)
        if done[i] or c > min(cost[i].min(), dist0[i] if seed[i] else np.inf) + 1e-9:
            continue
        done[i] = True
        if c > budget_m and not level[i]:
            continue
        cand = np.flatnonzero(~done)
        if not len(cand):
            break
        cand = cand[((lo[cand] <= hi[i] + reach) & (hi[cand] >= lo[i] - reach)).all(1)]
        if not len(cand):
            continue
        m = len(cand)
        ca, cb = a[cand], b[cand]
        touch = np.zeros(m, dtype=bool)
        for e in (a[i], b[i]):  # an end of i on candidate j
            dd, zz = _pt_seg(np.repeat(e[None], m, 0), ca, cb)
            dz = np.abs(zz - e[2])
            touch |= (dd <= join_m + hw[cand]) & (~np.isfinite(dz) | (dz < DECK_DZ_M))
        for k in (ca, cb):  # an end of candidate j on i
            dd, zz = _pt_seg(k, np.repeat(a[i][None], m, 0), np.repeat(b[i][None], m, 0))
            dz = np.abs(zz - k[:, 2])
            touch |= (dd <= join_m + hw[i]) & (~np.isfinite(dz) | (dz < DECK_DZ_M))
        if not touch.any():
            continue
        js = cand[touch]
        # from i's reached points (its ends; a seed's foot too) straight to j's ends
        pts_i = np.vstack([ends[i], foot[i][None]])  # (3, 3)
        cst_i = np.r_[cost[i], dist0[i] if seed[i] else np.inf]
        hop = np.hypot(ends[js][:, None, :, 0] - pts_i[None, :, None, 0],
                       ends[js][:, None, :, 1] - pts_i[None, :, None, 1])  # (J, 3 of i, 2 of j)
        new = (cst_i[None, :, None] + hop).min(1)  # (J, 2)
        for j, nc in zip(js, new):
            better = nc < cost[j]
            if better.any():
                cost[j] = np.minimum(cost[j], nc)
                if level[j] or cost[j].min() <= budget_m:
                    kept[j] = True
                heapq.heappush(heap, (float(cost[j].min()), int(j)))
    return kept


def _stacked_off(a: np.ndarray, b: np.ndarray, half_w: np.ndarray, road: np.ndarray, kept: np.ndarray,
                 deck: float) -> np.ndarray:
    """Kept segments stacked over / under the car's deck: True = drop.

    The walk follows a road up a ramp to the next garage level or spiral lap. A
    kept point is dropped (1) when it is not ``gt_geom.same_deck`` with
    ``deck`` and a kept point of another road on the car's deck, at least
    DECK_DZ_M away in z, is within DECK_STACK_M in plan (a level over / under
    the car's lanes); or (2) when a kept point of the same road, at least
    DECK_DZ_M away in z and nearer the car's ground, is within the wider half
    width (the spiral's lap over / under the car's lap). Points every
    DECK_STACK_STEP_M; one dropped point drops its segment.
    """
    out = np.zeros(len(a), dtype=bool)
    idx = np.flatnonzero(kept & np.isfinite(a[:, 2]) & np.isfinite(b[:, 2]))
    if len(idx) < 2:
        return out
    pts, sid = [], []
    for i in idx:
        k = max(1, int(math.ceil(math.hypot(*(b[i, :2] - a[i, :2])) / DECK_STACK_STEP_M)))
        t = np.linspace(0.0, 1.0, k + 1)[:, None]
        pts.append(a[i] + t * (b[i] - a[i]))
        sid.append(np.full(k + 1, i))
    P, I = np.vstack(pts), np.concatenate(sid)
    R = road[I]
    off = np.abs(P[:, 2] - deck)
    on = off < DECK_DZ_M
    hit = np.zeros(len(P), dtype=bool)
    # another road on the car's deck within DECK_STACK_M, >= DECK_DZ_M away in z
    po, pn = np.flatnonzero(~on), np.flatnonzero(on)
    for c0 in range(0, len(po), 256):
        q = po[c0:c0 + 256]
        near = np.hypot(P[q, None, 0] - P[None, pn, 0], P[q, None, 1] - P[None, pn, 1]) < DECK_STACK_M
        near &= (np.abs(P[q, None, 2] - P[None, pn, 2]) >= DECK_DZ_M) & (R[q][:, None] != R[pn][None, :])
        hit[q] = near.any(1)
    # the same road's lap within the wider half width, >= DECK_DZ_M away and nearer the ground
    for k in np.unique(R):
        q = np.flatnonzero(R == k)
        dxy = np.hypot(P[q, None, 0] - P[None, q, 0], P[q, None, 1] - P[None, q, 1])
        r = np.maximum(half_w[I[q]][:, None], half_w[I[q]][None, :])
        lap = (dxy < r) & (np.abs(P[q, None, 2] - P[None, q, 2]) >= DECK_DZ_M) & (off[q][None, :] < off[q][:, None])
        hit[q] |= lap.any(1)
    out[np.unique(I[hit])] = True
    return out


def deck_roads(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID) -> list[MapRoad]:
    """Only the road pieces on the car's deck (ego frame; a road without z is kept, 2-D).

    The car's ground is ``gt_geom.ego_ground_z(0.0)`` (the ref node is the ego
    origin). A segment stays when it is reached from road under the car on that
    ground along roads whose ends meet on one deck (``gt_geom.same_deck`` at
    each join; ``_deck_walk``, budget = the grid's far corner; a join reaches
    DECK_JOIN_M past the joined road's half width). A
    garage level or spiral lap 3.0 m up never meets the car's road on one
    deck; a ramp climbing from it does. Two guards keep the walk on the car's
    deck: a road off its ground (not same_deck at the plan foot) by more than
    DECK_GRADE_MAX per plan metre from the car is never walked, and where two
    kept surfaces stack (``_stacked_off``) the one off the car's deck, or
    farther from its ground, is dropped. A ramp-connected level that no lane
    of the car's level crosses within DECK_STACK_M stays (see DECK_STACK_M).
    A road kept only in part is split into runs.
    """
    with_z = [r for r in roads if r.z is not None and len(r.z) == len(r.xy) and np.isfinite(r.z).any()]
    if not with_z:
        return list(roads)
    segs = []
    for k, r in enumerate(with_z):
        z = np.asarray(r.z, dtype=np.float64)
        za, zb = (z, np.roll(z, -1)) if r.closed else (z[:-1], z[1:])
        a, b = _segments(r)
        for i in range(len(a)):
            segs.append((k, a[i][0], a[i][1], za[i], b[i][0], b[i][1], zb[i]))
    S = np.asarray(segs, dtype=np.float64).reshape(-1, 7)
    corner = float(max(np.hypot(x, y) for x in (grid.x_min, grid.x_max) for y in (grid.y_min, grid.y_max)))
    hw = np.asarray([with_z[int(k)].width_m / 2.0 for k in S[:, 0]])
    keep = _deck_walk(S[:, 1:4], S[:, 4:7], (0.0, 0.0), ego_ground_z(0.0),
                      seed_m=DECK_SEED_M, join_m=DECK_JOIN_M, budget_m=corner, half_w=hw, grade_max=DECK_GRADE_MAX)
    keep &= ~_stacked_off(S[:, 1:4], S[:, 4:7], hw, S[:, 0], keep, ego_ground_z(0.0))
    ids = {id(r): k for k, r in enumerate(with_z)}
    out: list[MapRoad] = []
    for r in roads:
        k = ids.get(id(r))
        if k is None:
            out.append(r)
            continue
        m = keep[S[:, 0] == k]
        if m.all():
            out.append(r)
            continue
        z = np.asarray(r.z, dtype=np.float64)
        n = len(r.xy)
        run: list[int] = []
        for i, ok in enumerate(m):
            if ok:
                run.append(i)
            if run and (not ok or i == len(m) - 1):
                idx = [j % n for j in range(run[0], run[-1] + 2)]
                out.append(MapRoad(r.xy[idx], r.width_m, z[idx]))
                run = []
    return out


def build_map_labels(roads: Sequence[MapRoad], *, grid: OccGrid = DEFAULT_GRID, ground_z: float = 0.2) -> MapLabels:
    """Ground-layer drivable / other over the whole grid + edge points (ego frame), car's deck only."""
    roads = deck_roads(roads, grid=grid)
    xy, ix, iy = _ground_layer(grid)
    gk = int(np.clip(np.floor((ground_z - grid.z_min) / grid.voxel_m), 0, grid.shape[2] - 1))
    drv = np.zeros(xy.shape[0], bool)
    for r in roads:
        a, b = _segments(r)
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
