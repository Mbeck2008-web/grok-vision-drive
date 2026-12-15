"""Multi-deck parking structures from a road dump: ``label_unsafe=garage_deck``.

Training-time only (the live path never imports this). A garage / parking
ramp has road surfaces stacked about one storey apart inside a small plan
footprint. The deck labels (``occ_map_labels.deck_roads``, ``signal_labels.
on_ego_deck``) pick one level from the nav graph alone, and the camera sees
the others, so a frame whose ego is inside such a structure is not a clean
label. This module finds the structures from map data only and flags those
frames; ``frame_quality.apply_frame_quality(drop_garage=True)`` drops them.

Detection (all numbers measured on the shipped road dumps, see
``notes/garage_mask_*``):

* Road polylines are densified to 1 m. A plan cell of ``STACK_CELL_M`` is
  *stacked* when two points in it differ in z by ``STACK_DZ_MIN_M`` ..
  ``STACK_DZ_MAX_M``. 2.5 m is under the 3.0 m deck spacing; 4.5 m is under
  the 5.5 m overpass surface gap. Real hill roads are >= 4.5 m apart in plan
  per 1.5 m of rise (slope <= 0.33), so they never share a 4 m cell at 2.5 m dz.
* Stacked cells within ``STACK_LINK_M`` of each other form a structure. A
  structure needs ``STRUCT_MIN_PTS`` stacked road points. On west_coast_usa
  the structure sizes have a gap: the largest rejected one (a lone overpass
  crossing) has <= 50 stacked points, the smallest kept one has > 80
  (threshold 50..80 gives the same 849 structure points). italy and
  east_coast_usa have none.
* A frame is flagged when the ego is within ``GARAGE_FOOTPRINT_M`` (plan) of
  a structure's stacked points. 20 m: ``garage_890825`` sits 15.6 m from its
  nearest stacked point.

``gt_geom`` / ``painted_lanes`` are not imported or changed.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

LABEL_UNSAFE_KEY = "label_unsafe"
GARAGE_DECK = "garage_deck"
STACK_CELL_M = 4.0
STACK_DZ_MIN_M = 2.5
STACK_DZ_MAX_M = 4.5
STACK_LINK_M = 8.0
STRUCT_MIN_PTS = 60
GARAGE_FOOTPRINT_M = 20.0
_STEP_M = 1.0


def densify(roads: Iterable[Any]) -> np.ndarray:
    """``(N, 3)`` x, y, z at <= 1 m along every road polyline that has z for both ends of a segment."""
    out: list[np.ndarray] = []
    for road in roads:
        xy = getattr(road, "xy", None)
        zs = getattr(road, "z", None)
        if xy is None or zs is None or len(xy) < 2:
            continue
        p = np.asarray(xy, dtype=float).reshape(-1, 2)
        z = np.asarray([float("nan") if v is None else v for v in zs], dtype=float)
        if len(z) != len(p):
            continue
        for a, b, za, zb in zip(p[:-1], p[1:], z[:-1], z[1:]):
            if not (math.isfinite(za) and math.isfinite(zb)):
                continue
            n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / _STEP_M)))
            t = (np.arange(n) / n)[:, None]
            out.append(np.c_[a + t * (b - a), za + t[:, 0] * (zb - za)])
    return np.vstack(out) if out else np.zeros((0, 3))


def structure_points(pts: np.ndarray) -> np.ndarray:
    """Plan ``(M, 2)`` of the road points inside stacked cells that belong to a structure of >= STRUCT_MIN_PTS."""
    if len(pts) == 0:
        return np.zeros((0, 2))
    cx = np.floor(pts[:, 0] / STACK_CELL_M).astype(np.int64)
    cy = np.floor(pts[:, 1] / STACK_CELL_M).astype(np.int64)
    key = cx * 1_000_003 + cy
    order = np.argsort(key, kind="stable")
    key, z = key[order], pts[order, 2]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ends = np.r_[starts[1:], len(key)]
    lo = np.minimum.reduceat(z, starts)
    hi = np.maximum.reduceat(z, starts)
    stacked: list[int] = []
    for s, e, a, b in zip(starts, ends, lo, hi):
        if b - a < STACK_DZ_MIN_M:
            continue
        zz = np.sort(z[s:e])
        d = zz[None, :] - zz[:, None]
        if bool(((d >= STACK_DZ_MIN_M) & (d <= STACK_DZ_MAX_M)).any()):
            stacked.append(int(s))
    if not stacked:
        return np.zeros((0, 2))
    sel = np.zeros(len(key), bool)
    for s in stacked:
        sel[s:ends[np.searchsorted(starts, s)]] = True
    xy = pts[order][sel][:, :2]
    # structures: stacked points chained within STACK_LINK_M (cell hash, union by label propagation)
    n = len(xy)
    lab = np.arange(n)
    g = np.floor(xy / STACK_LINK_M).astype(np.int64)
    gk = g[:, 0] * 1_000_003 + g[:, 1]
    buckets: dict[int, list[int]] = {}
    for i, k in enumerate(gk.tolist()):
        buckets.setdefault(k, []).append(i)

    def find(i: int) -> int:
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i

    for i in range(n):
        gx, gy = int(g[i, 0]), int(g[i, 1])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((gx + dx) * 1_000_003 + gy + dy, ()):
                    if j > i and float(np.hypot(*(xy[i] - xy[j]))) <= STACK_LINK_M:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            lab[max(ri, rj)] = min(ri, rj)
    roots = np.asarray([find(i) for i in range(n)])
    _, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    return xy[cnt[inv] >= STRUCT_MIN_PTS]


def garage_zones(roads: Iterable[Any]) -> np.ndarray:
    """Plan points of every multi-deck structure on the map (empty array: none)."""
    return structure_points(densify(roads))


def ego_xy(row: Mapping[str, Any]) -> tuple[float, float] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    pos = ego.get("pos") if isinstance(ego, Mapping) else None
    if pos is None:
        pos = row.get("pos")
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 2):
        return None
    try:
        x, y = float(pos[0]), float(pos[1])
    except (TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def in_garage(xy: tuple[float, float] | None, zones: np.ndarray) -> bool:
    """True when ``xy`` is within GARAGE_FOOTPRINT_M (plan) of a structure point."""
    if xy is None or len(zones) == 0:
        return False
    near = np.abs(zones[:, 0] - xy[0]) <= GARAGE_FOOTPRINT_M
    if not bool(near.any()):
        return False
    z = zones[near]
    return bool((np.hypot(z[:, 0] - xy[0], z[:, 1] - xy[1]) <= GARAGE_FOOTPRINT_M).any())


def flag_rows(rows: Sequence[Mapping[str, Any]], zones: np.ndarray) -> tuple[list[dict[str, Any]], int]:
    """Copies of ``rows``; a row whose ego is in a structure gets ``label_unsafe="garage_deck"``. Returns (rows, count)."""
    out: list[dict[str, Any]] = []
    n = 0
    for row in rows:
        r = dict(row)
        if in_garage(ego_xy(r), zones):
            r[LABEL_UNSAFE_KEY] = GARAGE_DECK
            n += 1
        out.append(r)
    return out, n


def drop_label_unsafe(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows with no ``label_unsafe`` flag."""
    return [dict(r) for r in rows if not r.get(LABEL_UNSAFE_KEY)]
