"""Which deck is the ego on (training labels only; never imported by the runtime).

One rule for every labeler that compares a map height with the ego's
(gt_geom road snap, junction_grade, painted_lanes, signal_labels,
occ_map_labels). Measured on real map geometry
(``/workspace/shared-cache/gvd-research-data-labels.md`` section 1):

* west_coast_usa has decks exactly 3.0 m apart: the spiral ramp 894606
  (85.29 vs 88.29 at (-703.08, 734.47)) and garage levels 890825 / 890810
  (97.36 vs 100.36). The state ``pos`` is the ref node, p50 +0.11 / +0.24 m
  (p95 +0.32 / +0.42 m) above the nav surface (clip_000 / clip015). A fixed
  ``|dz| <= 3.0`` against the ref node therefore takes the level above
  (3.0 - h < 3.0) as the car's own road.
* So: subtract the ref height (``surface_z``), pick the nearest road surface
  under the car (``nearest_deck``), and call a road the same deck only within
  ``DECK_SAME_M`` of it: half the smallest measured spacing (1.5 m). Budget on
  the right road: h error <= 0.42 m + cross-slope 0.6 m + node off-chord p99
  0.19 m = 1.21 m < 1.5 m.
* Signals: instance ``pos.z`` sits on the road (|z - nav| <= 0.91 m for all
  331 wcusa signals with nav within 15 m; ``notes/zgate/signal_z.json``).

No height (None / NaN / inf) means no gate: callers keep the 2-D path.
"""
from __future__ import annotations

import heapq
import math
from typing import Iterable

import numpy as np

# Ref node above the road surface: rounded midpoint of the two measured p50s (0.11, 0.24 m).
H_REF_M = 0.2
# Same deck: half the smallest measured deck spacing (3.0 m, wcusa spiral + garage).
DECK_SAME_M = 1.5
# The nearest surface is the car's deck only this close to the car's surface z.
# Node off-chord max 1.70 m (wcusa) + h residual 0.22 m = 1.92 m; under a 3.0 m
# deck with no road of its own the car sees >= 3.0 - 0.22 = 2.78 m. Between them.
DECK_ASSIGN_M = 2.0
# Steepest grade allowed between the car and a far map point (wcusa drivable nav grade p99 24.8%).
GRADE_MAX = 0.25


def finite_z(z: object) -> float | None:
    """``float(z)`` when finite, else None (None, NaN, inf, bool, junk)."""
    if z is None or isinstance(z, bool):
        return None
    try:
        value = float(z)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def surface_z(ego_z: object, h_ref: float = H_REF_M) -> float | None:
    """Road-surface height under the car from the ref-node ``ego_z``; None without one."""
    z = finite_z(ego_z)
    return None if z is None else z - float(h_ref)


def nearest_deck(surface: float | None, candidates: Iterable[object]) -> float | None:
    """The candidate road-surface height nearest ``surface``: the car's deck.

    Candidates are surface heights of roads under the car in plan. None when
    there is no surface z (2-D), or no candidate within ``DECK_ASSIGN_M``: then
    the car's own surface z is the deck (see ``ego_deck``).
    """
    if surface is None:
        return None
    best: float | None = None
    for c in candidates:
        cz = finite_z(c)
        if cz is None:
            continue
        if best is None or abs(cz - surface) < abs(best - surface):
            best = cz
    if best is None or abs(best - surface) > DECK_ASSIGN_M:
        return None
    return best


def ego_deck(ego_z: object, candidates: Iterable[object] = (), h_ref: float = H_REF_M) -> float | None:
    """Deck height for a car at ref-node ``ego_z``: nearest road surface, else its own surface z."""
    surface = surface_z(ego_z, h_ref)
    if surface is None:
        return None
    deck = nearest_deck(surface, candidates)
    return surface if deck is None else deck


def same_deck(z: object, deck: float | None, tol: float = DECK_SAME_M) -> bool:
    """True unless both heights are known and more than ``tol`` apart."""
    zz = finite_z(z)
    if deck is None or zz is None:
        return True
    return abs(zz - deck) <= tol


def same_deck_far(z: object, deck: float | None, plan_m: float, tol: float = DECK_SAME_M,
                  grade: float = GRADE_MAX) -> bool:
    """``same_deck`` with ``grade * plan_m`` extra for a point ``plan_m`` away in plan.

    For a point not linked to the car's road (a signal, an occupancy cell):
    a road climbing at <= ``GRADE_MAX`` toward it stays the same deck, and a
    deck stacked over the car is rejected out to ``(spacing - tol) / grade``
    (3.0 m: 6 m; the 10.5 m clip015 tunnel roof: 36 m).
    """
    return same_deck(z, deck, tol + float(grade) * max(0.0, float(plan_m)))


def _pt_seg(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plan distance from points ``p`` (M,3) to segments ``a``->``b`` (M,3), and the segment z at the foot."""
    d = b[:, :2] - a[:, :2]
    l2 = np.maximum((d ** 2).sum(1), 1e-12)
    t = np.clip(((p[:, :2] - a[:, :2]) * d).sum(1) / l2, 0.0, 1.0)
    foot = a[:, :2] + t[:, None] * d
    return np.hypot(*(p[:, :2] - foot).T), a[:, 2] + t * (b[:, 2] - a[:, 2])


def continuous_mask(
    a: np.ndarray,
    b: np.ndarray,
    origin_xy: tuple[float, float],
    deck: float | None,
    *,
    seed_m: float,
    join_m: float,
    budget_m: float,
    tol: float = DECK_SAME_M,
) -> np.ndarray:
    """Segments (``a``->``b``, (N,3) xyz) on the car's deck by along-surface continuity.

    Seeds: segments within ``seed_m`` of the car in plan whose height at the
    plan foot is within ``tol`` of ``deck``. Two segments touch when an end of
    one is within ``join_m`` in plan of the other AND within ``tol`` of its
    height there. A touching segment joins when one of its ends is reached
    within ``budget_m`` (plan metres, straight hops end to end from the car).
    Grade adds nothing (a line's next piece starts where it ends), so a 20%
    ramp keeps its paint; a deck stacked 3 m over the car never touches the
    car's surface within ``tol``. Reaching it along the surface (the next
    spiral lap, one lap ~80 m) is cut by the budget. ``deck`` None keeps
    every segment (2-D); an end without z touches in plan only.
    """
    n = len(a)
    if deck is None or n == 0:
        return np.ones(n, dtype=bool)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    o = np.asarray([float(origin_xy[0]), float(origin_xy[1]), 0.0])
    dist0, zfoot = _pt_seg(np.repeat(o[None], n, 0), a, b)
    d = b[:, :2] - a[:, :2]
    t0 = np.clip(((o[:2] - a[:, :2]) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-12), 0.0, 1.0)
    foot = np.concatenate([a[:, :2] + t0[:, None] * d, zfoot[:, None]], 1)
    ends = np.stack([a, b], 1)  # (N, 2, 3)
    # cost to reach each end: along the seed segment from the foot, else straight hops
    cost = np.full((n, 2), np.inf)
    kept = np.zeros(n, dtype=bool)
    seed = (dist0 <= seed_m) & (~np.isfinite(zfoot) | (np.abs(zfoot - deck) <= tol))
    heap: list[tuple[float, int]] = []
    for i in np.flatnonzero(seed):
        cost[i] = np.hypot(*(ends[i, :, :2] - o[:2]).T)
        kept[i] = True
        heapq.heappush(heap, (float(dist0[i]), int(i)))
    # every cost is a sum of straight hops from the car, so a segment farther
    # than the budget in plan can never be reached: leave it out of the walk
    done = dist0 > budget_m
    while heap:
        c, i = heapq.heappop(heap)
        if done[i] or c > min(cost[i].min(), dist0[i] if seed[i] else np.inf) + 1e-9:
            continue
        done[i] = True
        if c > budget_m:
            continue
        cand = np.flatnonzero(~done)
        if not len(cand):
            break
        m = len(cand)
        ca, cb = a[cand], b[cand]
        touch = np.zeros(m, dtype=bool)
        for e in (a[i], b[i]):  # an end of i on candidate j
            dd, zz = _pt_seg(np.repeat(e[None], m, 0), ca, cb)
            dz = np.abs(zz - e[2])
            touch |= (dd <= join_m) & (~np.isfinite(dz) | (dz <= tol))
        for k in (ca, cb):  # an end of candidate j on i
            dd, zz = _pt_seg(k, np.repeat(a[i][None], m, 0), np.repeat(b[i][None], m, 0))
            dz = np.abs(zz - k[:, 2])
            touch |= (dd <= join_m) & (~np.isfinite(dz) | (dz <= tol))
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
                if cost[j].min() <= budget_m:
                    kept[j] = True
                heapq.heappush(heap, (float(cost[j].min()), int(j)))
    return kept
