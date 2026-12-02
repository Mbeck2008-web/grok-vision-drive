#!/usr/bin/env python3
"""Painted-lane deck gate: bounded cost per call, same masks as the unbounded search (#291). CPU, no BeamNG.

``PaintedLanes._ego_deck`` (the deck gate behind ``lane_at``, ``stop_lines_ahead``
and ``masked_cross_paint``) runs inside the live tick with ``--drive-log-gt``
(``run_vision`` -> ``PaintLaneGt.sample`` -> ``lane_at``). At ca5cb5e it grew a
nearest-first search over the whole 125 m window per call and filled per-segment
join / stack geometry on first use: on west_coast_usa's road network as paint
(Skeptic's probe) p99 238 ms, max 4.1 s per call. The gate now builds that
geometry at load and bounds the search for the LIVE caller only: ``PaintLaneGt`` builds
``PaintedLanes(decals, deck_work_max=_DECK_WORK_MAX)``; every offline labeller builds
``PaintedLanes(decals)`` and runs exact (r4 Fix 3: a global budget dropped real stop bars in
label_stoplines). A capped call sets ``last_deck_capped`` (the result is incomplete).

Real network subset: every west_coast_usa road with an edge in a 500 m box around
its densest paint (cell (10, 36): 12.8k segments in one window), both edges as
paint, poses along the 12 longest roads there.

Checks:
- cost: every call's search work <= _DECK_WORK_MAX (+ one segment's joins), and
  wall clock per call (first pass, cold) p99 <= 100 ms, max <= 250 ms (budget
  ~25 ms on a quiet box; the margin is for a loaded box).
- the budget never changes a lane and only ever drops paint (mask with the
  budget is a subset of the mask without it).
- same masks as the reference: the ca5cb5e algorithm (per-segment joins,
  CONFLICT_CELL_M cells, Dijkstra over the window, seeds nearest first in 3D), written out here, on real
  dense / spiral / garage poses.
- stop / cross under the budget (r4 Fix 2): on stacked scenes at every budget, stop_lines_ahead /
  masked_cross_paint are a subset of the exact result with no other-deck bar, an uncapped call is
  exact, and a capped call is flagged.
- budget scope (r4 Fix 3): offline default is exact (even if the live constant were 0);
  label_stoplines on the real-network case where the live budget loses stop bars writes the exact
  bars; a capped label row is marked incomplete; the live caller (PaintLaneGt) passes the budget and
  withholds a capped tick's label.
P6 (hypothesis): random scenes (ego road with a ramp, up to 3 decks -12..12 m off it at any
   angle, random paint): without the budget the mask is the reference's; with any budget it is a
   subset of it and no two kept segments are stacked.
P7 (hypothesis): the same scenes plus stop bars / cross stripes on any deck, any budget 0..400:
   stop / cross are a subset of the exact result, and equal to it when the call is not flagged capped.
"""
from __future__ import annotations

import gzip
import heapq
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep (requirements-dev.txt)
    given = None

from python.debug import gt_geom  # noqa: E402
from python.debug import painted_lanes as pl  # noqa: E402
from python.debug.painted_lanes import PaintedLanes  # noqa: E402

WCUSA = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
BOX = (262.0, 912.0, 250.0)  # centre x, y and half size, m
P99_MS, MAX_MS = 100.0, 250.0
NO_BUDGET = 10 ** 12
NORTH = (0.0, 1.0, 0.0)


def _decal(points, material="line_white"):
    return {"material": material, "nodes": [[float(x), float(y), float(z), 0.2] for x, y, z in points]}


def _edge_paint(edges):
    return [_decal([tuple(p[k]) for p in edges]) for k in ("left", "right")]


def _poses(edges, every=2):
    out = []
    for i in range(1, len(edges) - 1, every):
        m0, m1 = edges[i - 1]["middle"], edges[i + 1]["middle"]
        d = (m1[0] - m0[0], m1[1] - m0[1], 0.0)
        if math.hypot(d[0], d[1]) > 1e-3:
            out.append((i, edges[i]["middle"], d))
    return out


_NET: dict | None = None


def _net():
    global _NET
    if _NET is None and WCUSA.exists():
        _NET = json.load(gzip.open(WCUSA))["road_network"]
    return _NET


def _subset():
    """(PaintedLanes, poses) for the real-network box, or None without the fixture."""
    net = _net()
    if net is None:
        return None
    cx, cy, half = BOX
    paint, roads = [], []
    for rid in sorted(net):
        r = net[rid]
        ed = r.get("edges") if isinstance(r, dict) else None
        if not ed or len(ed) < 2:
            continue
        if any(abs(e["middle"][0] - cx) <= half and abs(e["middle"][1] - cy) <= half for e in ed):
            paint += _edge_paint(ed)
            roads.append((rid, ed))
    lanes = PaintedLanes(paint, deck_work_max=pl._DECK_WORK_MAX)  # the live caller's budget
    roads.sort(key=lambda x: (-len(x[1]), x[0]))
    poses = [((m[0], m[1], m[2] + 0.25), d) for _rid, ed in roads[:12] for _i, m, d in _poses(ed)
             if abs(m[0] - cx) <= half and abs(m[1] - cy) <= half]
    return lanes, poses


_SUB = None


def _sub():
    global _SUB
    if _SUB is None:
        _SUB = _subset() or False
    return _SUB or None


def _window(lanes, pos):
    """The window ``PaintedLanes._frame`` gates: segment ids in the 5 x 5 grid cells around ``pos``."""
    cx, cy = int(float(pos[0]) // pl._CELL), int(float(pos[1]) // pl._CELL)
    idx = [lanes.grid[(cx + a, cy + b)] for a in range(-2, 3) for b in range(-2, 3) if (cx + a, cy + b) in lanes.grid]
    return np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)


def _mask(lanes, pos, budget=None):
    """Gate mask over the window; ``budget`` None: the instance's own, else that work budget for this call."""
    idx = _window(lanes, pos)
    old = lanes.deck_work_max
    if budget is not None:
        lanes.deck_work_max = budget
    try:
        lanes._last_deck = None
        return idx, lanes._ego_deck(idx, pos)
    finally:
        lanes.deck_work_max = old


class _Reference:
    """The ca5cb5e deck gate, unbounded: joins and CONFLICT_CELL_M points per segment, Dijkstra over the window."""

    def __init__(self, lanes: PaintedLanes) -> None:
        self.segs, self.mid, self.grid = lanes.segs, lanes._mid, lanes.grid
        self.nbrs: dict = {}
        self.pts: dict = {}

    def near(self, j):
        cx, cy = int(self.mid[j, 0] // pl._CELL), int(self.mid[j, 1] // pl._CELL)
        idx = [self.grid[(cx + a, cy + b)] for a in range(-2, 3) for b in range(-2, 3) if (cx + a, cy + b) in self.grid]
        return np.concatenate(idx)

    def neighbours(self, j):
        got = self.nbrs.get(j)
        if got is None:
            c = self.near(j)
            c = c[c != j]
            sj, sc = self.segs[j], self.segs[c]
            ok = np.zeros(len(c), dtype=bool)
            for k in (0, 3):
                d, zf = pl._plan_foot(sj[k], sj[k + 1], sc)
                ok |= (d <= pl.JOIN_M) & gt_geom.same_deck(zf, sj[k + 2])
                d, zf = pl._plan_foot(sc[:, k], sc[:, k + 1], sj[None, :])
                ok |= (d <= pl.JOIN_M) & gt_geom.same_deck(zf, sc[:, k + 2])
            c = c[ok]
            got = self.nbrs[j] = (c, np.hypot(*(self.mid[c] - self.mid[j]).T))
        return got

    def points(self, j):
        got = self.pts.get(j)
        if got is None:
            a, b = self.segs[j, :3], self.segs[j, 3:]
            n = max(2, int(math.ceil(float(np.hypot(*(b[:2] - a[:2]))) / pl.CONFLICT_CELL_M)) + 1)
            got = []
            for x, y, z in a + np.linspace(0.0, 1.0, n)[:, None] * (b - a):
                cx, cy = int(math.floor(x / pl.CONFLICT_CELL_M)), int(math.floor(y / pl.CONFLICT_CELL_M))
                got.append((float(z), [(cx + u, cy + v) for u in (-1, 0, 1) for v in (-1, 0, 1)], (cx, cy)))
            self.pts[j] = got
        return got

    def deck(self, idx, pos):
        n = len(idx)
        kept = np.zeros(n, dtype=bool)
        if not n:
            return kept
        s = self.segs[idx]
        ground = gt_geom.ego_ground_z(float(pos[2]))
        dist, zf = pl._plan_foot(float(pos[0]), float(pos[1]), s)
        seed = np.flatnonzero(gt_geom.same_deck(zf, ground))
        best = np.full(n, np.inf)
        # Seeds nearest first in 3D (#297 Fix 3): plan distance and height from the car's ground. At one of the 113
        # real poses (-713.66, 752.20, 91.71) on spiral 894606 the plan-order reference differs: both pieces are the
        # car's OWN road (91.29 m: behind the car on its own level, spiral node #15; 88.29 m: one lap down, ahead, #91).
        # Plan order kept the road-arc-farther lap by a 0.07 m paint-arc tie; the 3D order keeps the road-arc-nearer
        # piece (38.7 vs 39.4 m along the road; Skeptic r5 logs/garage_roadarc.txt).
        best[seed] = np.hypot(dist[seed], zf[seed] - ground) + np.where(dist[seed] <= pl.SEARCH_M, 0.0, pl._FAR_ARC_M)
        heap = [(float(best[k]), int(k)) for k in seed]
        heapq.heapify(heap)
        local = np.full(len(self.segs), -1, dtype=np.int64)
        local[idx] = np.arange(n)
        done = np.zeros(n, dtype=bool)
        cells: dict = {}
        while heap:
            arc, k = heapq.heappop(heap)
            if done[k] or arc > best[k]:
                continue
            done[k] = True
            g = int(idx[k])
            pts = self.points(g)
            if any(not (gt_geom.same_deck(z, c[0]) and gt_geom.same_deck(z, c[1]))
                   for z, around, _ in pts for c in map(cells.get, around) if c is not None):
                continue
            kept[k] = True
            for z, _, key in pts:
                c = cells.setdefault(key, [z, z])
                c[0], c[1] = min(c[0], z), max(c[1], z)
            nb, hop = self.neighbours(g)
            m = local[nb]
            on = m >= 0
            m, arcs = m[on], arc + hop[on]
            better = (arcs < best[m]) & ~done[m]
            for mm, cc in zip(m[better].tolist(), arcs[better].tolist()):
                best[mm] = cc
                heapq.heappush(heap, (cc, mm))
        return kept


def _no_stacked_pair(lanes, idx, kept):
    """No two kept segments are stacked (``_stack_pairs``: a point of one within a CONFLICT_CELL_M cell
    neighbourhood of the other, not ``same_deck``), checked on points directly."""
    ids = idx[kept]
    if len(ids) < 2:
        return True
    ref = _Reference(lanes)
    cells: dict = {}
    for g in ids.tolist():
        for z, _around, key in ref.points(g):
            cells.setdefault(key, []).append((z, g))
    for g in ids.tolist():
        for z, around, _key in ref.points(g):
            for c in around:
                for z2, g2 in cells.get(c, ()):
                    if g2 != g and not gt_geom.same_deck(z, z2):
                        return False
    return True


# ------------------------------------------------------------ deterministic checks


def check_cost_real_network() -> None:
    """Every call is bounded: search work <= _DECK_WORK_MAX (+ one segment), p99 <= 100 ms, max <= 250 ms."""
    sub = _sub()
    if sub is None:
        skip_check("paint_cost_real", "west_coast_usa road fixture missing")
        return
    lanes, poses = sub
    budget = lanes.deck_work_max
    deg = int(np.diff(lanes._jptr).max(initial=0) + np.diff(lanes._sptr).max(initial=0)) + 2 if budget else 0
    ts, over = [], []
    lanes._last_deck = None
    for p, d in poses:
        t0 = time.perf_counter()
        lanes.lane_at(p, d)
        ts.append((time.perf_counter() - t0) * 1e3)
        work = getattr(lanes, "last_deck_work", None)
        if budget is not None and work is not None and work > budget + deg:
            over.append((p, work))
    t = np.asarray(ts)
    p99 = float(np.percentile(t, 99))
    print(f"  {len(lanes.segs)} segs, {len(poses)} poses: p50 {np.median(t):.1f} p99 {p99:.1f} max {t.max():.1f} ms;"
          f" >100 ms {(t > 100).sum()}, >250 ms {(t > 250).sum()}", flush=True)
    assert p99 <= P99_MS and t.max() <= MAX_MS, f"per-call p99 {p99:.0f} ms (<= {P99_MS:.0f}), max {t.max():.0f} ms (<= {MAX_MS:.0f})"
    assert budget == pl._DECK_WORK_MAX, "the live deck gate has no per-call budget (_DECK_WORK_MAX)"
    assert not over, f"{len(over)} calls over the work budget, e.g. {over[:2]}"


def check_budget_keeps_lanes_only_drops() -> None:
    """The budget never changes a lane, and only ever drops paint (mask with it subset of the mask without)."""
    sub = _sub()
    if sub is None:
        skip_check("paint_cost_budget", "west_coast_usa road fixture missing")
        return
    lanes, poses = sub
    bad, capped = [], 0
    for p, d in poses[::5]:
        old = lanes.deck_work_max
        lanes._last_deck = None
        got = lanes.lane_at(p, d)
        capped += lanes.last_deck_capped
        lanes.deck_work_max = None
        try:
            lanes._last_deck = None
            want = lanes.lane_at(p, d)
            assert not lanes.last_deck_capped
        finally:
            lanes.deck_work_max = old
        _idx, a = _mask(lanes, p)
        _idx, b = _mask(lanes, p, NO_BUDGET)
        if got != want or (a & ~b).any():
            bad.append((p, got, want, int((a & ~b).sum())))
    print(f"  {len(poses[::5])} poses, {capped} over the budget", flush=True)
    assert not bad, f"{len(bad)} poses changed by the budget, e.g. {bad[:2]}"


def check_matches_reference_real() -> None:
    """Without the budget, the mask is the ca5cb5e algorithm's on real dense, spiral and garage poses;
    with it, a subset."""
    sub = _sub()
    net = _net()
    if sub is None or net is None:
        skip_check("paint_cost_reference", "west_coast_usa road fixture missing")
        return
    cases = [(sub[0], p) for p, _d in sub[1][::23]]
    for ids in (("894606",), ("890825", "890810")):
        paint, poses = [], []
        for rid in ids:
            e = (net.get(f"{rid}.0") or net.get(rid))["edges"]
            paint += _edge_paint(e)
            poses += [(m[0], m[1], m[2] + h) for _i, m, _d in _poses(e, every=7) for h in (0.11, 0.42)]
        lanes = PaintedLanes(paint, deck_work_max=pl._DECK_WORK_MAX)
        cases += [(lanes, p) for p in poses]
    refs: dict = {}
    bad = []
    for lanes, p in cases:
        ref = refs.setdefault(id(lanes), _Reference(lanes))
        idx, got = _mask(lanes, p, NO_BUDGET)
        want = ref.deck(idx, p)
        _idx, capped = _mask(lanes, p)
        if not np.array_equal(got, want) or (capped & ~want).any():
            bad.append((p, int((got != want).sum()), int((capped & ~want).sum())))
    print(f"  {len(cases)} poses", flush=True)
    assert not bad, f"{len(bad)} of {len(cases)} masks differ from the reference, e.g. {bad[:3]}"


def check_rule_edges_match_reference() -> None:
    """Rule edges the real network does not hit: joins of long two-node decals with midpoints two _CELL
    cells apart, a join at exactly DECK_DZ_M (not joined), and in-window paint linked to own-deck paint
    only through a segment outside the window (not reached). Joins and masks are the ca5cb5e algorithm's."""
    long_ = [_decal([(45.0 * i, -3.0, 0.0), (45.0 * (i + 1), -3.0, 0.0)]) for i in range(-2, 4)]
    long_.append(_decal([(-60.0, 1.0, 1.5), (180.0, 1.0, 1.5)]))  # 4 m from the chain, dz exactly DECK_DZ_M
    x0 = -2 * pl._CELL  # west edge of the window around grid cell (0, 0)
    side = [_decal([(x0 + 0.5, 5.5, 0.0), (x0 + 20.0, 5.5, 0.0)]),  # own deck, in the window (grid cell (-2, 0))
            _decal([(x0 - 0.5, 9.5, 1.0), (x0 - 0.5, 10.5, 1.0)]),  # outside, joined to both
            _decal([(x0 + 0.5, 14.5, 2.0), (x0 + 20.0, 14.5, 2.0)])]  # in that cell, not own deck
    bad = []
    for name, paint, poses in (("long", long_, [(1.0, -3.0, 0.11), (100.0, -3.0, 0.11), (1.0, 1.0, 1.61)]),
                               ("side", side, [(1.0, 1.0, 0.11), (x0 + 10.0, 5.5, 0.11)])):
        lanes = PaintedLanes(paint)
        ref = _Reference(lanes)
        for j in range(len(lanes.segs)):
            want = set(ref.neighbours(j)[0].tolist())
            got = set(lanes._jto[lanes._jptr[j]:lanes._jptr[j + 1]].tolist())
            if got != want:
                bad.append((name, "joins", j, sorted(got ^ want)[:4]))
        for p in poses:
            idx, got = _mask(lanes, p, NO_BUDGET)
            want = ref.deck(idx, p)
            if not np.array_equal(got, want):
                bad.append((name, p, int((got != want).sum())))
    assert not bad, f"{len(bad)} rule edges differ from the reference, e.g. {bad[:3]}"


# ------------------------------------------------------------ stop / cross under the budget, budget scope (r4)


def _key(bars):
    return sorted((round(b["y_m"], 2), round(b["x0"], 2), round(b["x1"], 2)) for b in bars)


def _bar(y0, y1, z, x=3.0):
    """Paint across the car at y0 (x=-x) .. y1 (x=+x): a stop bar (y0 == y1) or a ~56 deg stripe (y1 = y0 + 4)."""
    return _decal([(-x, y0, z), (x, y1, z)])


def _capped_scenes():
    """(paint, pos, other-deck bar ys). Ego lane +-1.75 at z=0 (or 20% grade); another deck dz off it, either
    the same lane over the car (seeds stacked) or only over y >= 30 (seeds clear, far paint stacked); stop
    bars and cross stripes on both decks."""
    out = []
    for dz in (3.0, -3.0, 6.0):
        for grade in (0.0, 0.2):
            for far in (False, True):
                z = (lambda g: (lambda y: g * y))(grade)
                y0 = 30.0 if far else -20.0
                paint = [_decal([(x, y, z(y)) for y in range(-20, 81, 5)]) for x in (-1.75, 1.75)]
                paint += [_decal([(x, y, z(y) + dz) for y in range(int(y0), 81, 5)]) for x in (-1.75, 1.75)]
                other = (52.0, 62.0) if far else (20.0, 30.0)
                paint += [_bar(other[0], other[0], z(other[0]) + dz), _bar(other[1], other[1] + 4.0, z(other[1]) + dz)]
                paint += [_bar(12.0, 12.0, z(12.0)), _bar(40.0, 44.0, z(42.0))]
                out.append((paint, (0.0, 0.0, 0.25), (other[0], other[1] + 2.0)))
    return out


def check_capped_stop_cross_subset_flagged() -> None:
    """r4 Fix 2: at budgets 0..39, ~80 steps up to the exact work and work-2..work+1, on stacked scenes: stop_lines_ahead / masked_cross_paint are a
    subset of the exact (no budget) result, never hold the other deck's bar / stripe, equal it when the call is not
    flagged capped; capped calls happen and their ungated paint would hold the other deck's bar (the check is live).
    Kills r4 Q3 / Q4 (capped -> ungated)."""
    bad, n_capped, live = [], 0, 0
    for paint, pos, other_ys in _capped_scenes():
        exact = PaintedLanes(paint)
        e_stop, e_cross = _key(exact.stop_lines_ahead(pos, NORTH)), _key(exact.masked_cross_paint(pos, NORTH))
        work = exact.last_deck_work
        assert not exact.last_deck_capped
        if any(abs(b[0] - y) < 1.0 for b in e_stop + e_cross for y in other_ys):
            bad.append(("exact holds the other deck", pos, e_stop, e_cross))
        lanes = PaintedLanes(paint, deck_work_max=0)
        raw = PaintedLanes(paint)
        raw_other = any(abs(b[0] - y) < 1.0 for b in _key(raw.stop_lines_ahead(pos, NORTH, z_max_m=None))
                        for y in other_ys)
        budgets = sorted({*range(0, 40), *range(0, work + 3, max(1, work // 80)), work - 2, work - 1, work, work + 1})
        for budget in budgets:
            lanes.deck_work_max, lanes._last_deck = budget, None
            stop = _key(lanes.stop_lines_ahead(pos, NORTH))
            capped_s = lanes.last_deck_capped
            cross = _key(lanes.masked_cross_paint(pos, NORTH))
            capped = lanes.last_deck_capped
            if capped != capped_s:
                bad.append(("flag differs between the two calls at one pose", budget))
            if not set(stop) <= set(e_stop) or not set(cross) <= set(e_cross):
                bad.append(("not a subset", budget, stop, e_stop, cross, e_cross))
            if any(abs(b[0] - y) < 1.0 for b in stop + cross for y in other_ys):
                bad.append(("other deck's bar", budget, stop, cross))
            if capped and budget >= work:
                bad.append(("flagged capped at a budget the exact search fits in", budget, work))
            if not capped and (stop != e_stop or cross != e_cross):
                bad.append(("unflagged but not exact", budget, stop, e_stop, cross, e_cross))
            if capped:
                n_capped += 1
                live += raw_other
    print(f"  {len(_capped_scenes())} scenes, {n_capped} capped calls, {live} with the other deck's bar ungated",
          flush=True)
    assert not bad, f"{len(bad)} budget cases wrong, e.g. {bad[:3]}"
    assert n_capped >= 20 and live >= 20, (n_capped, live)


# Skeptic's r4 q2 rows: whole wcusa network as paint, the live budget drops these stop bars (logs/q2_net.txt).
NET_CASE = (-718.7, 742.3, 150.0)  # centre x, y; half size of the road box, m


def _net_case():
    net = _net()
    if net is None:
        return None
    cx, cy, half = NET_CASE
    paint, roads = [], []
    for rid in sorted(net):
        r = net[rid]
        ed = r.get("edges") if isinstance(r, dict) else None
        if ed and len(ed) >= 2 and any(abs(e["middle"][0] - cx) <= half and abs(e["middle"][1] - cy) <= half
                                       for e in ed):
            paint += _edge_paint(ed)
            roads.append(ed)
    poses = [((m[0], m[1], m[2] + 0.25), d) for ed in roads for _i, m, d in _poses(ed)
             if abs(m[0] - cx) <= 40.0 and abs(m[1] - cy) <= 40.0]
    return paint, poses


def check_offline_default_exact_even_if_live_budget_zero() -> None:
    """r4 Fix 3: an offline PaintedLanes(decals) never reads the live budget: with _DECK_WORK_MAX forced to 0 it
    still gives the exact stop / cross / lanes and never flags; the live budget is opt-in per instance."""
    old = pl._DECK_WORK_MAX
    bad = []
    try:
        for paint, pos, _ys in _capped_scenes():
            want = PaintedLanes(paint)
            w = (_key(want.stop_lines_ahead(pos, NORTH)), _key(want.masked_cross_paint(pos, NORTH)),
                 want.lane_at(pos, NORTH))
            pl._DECK_WORK_MAX = 0
            got = PaintedLanes(paint)
            g = (_key(got.stop_lines_ahead(pos, NORTH)), _key(got.masked_cross_paint(pos, NORTH)),
                 got.lane_at(pos, NORTH))
            pl._DECK_WORK_MAX = old
            if got.deck_work_max is not None or got.last_deck_capped or g != w:
                bad.append((pos, got.deck_work_max, g, w))
    finally:
        pl._DECK_WORK_MAX = old
    assert not bad, f"offline default read the live budget: {bad[:2]}"
    for v in (-1, 1.5, True, "8"):
        try:
            PaintedLanes([], deck_work_max=v)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"deck_work_max={v!r} accepted")


def check_label_stoplines_exact_on_capped_case() -> None:
    """r4 Fix 3: on the real-network case where the live budget drops stop bars (Skeptic's q2 rows, e.g. the bar
    at 18.75 m from (-718.7, 742.3, 84.5)), scripts/label_stoplines.py writes the exact bars on every pose and no
    row is marked incomplete; the same rows labelled with a budgeted paint are marked incomplete."""
    import tempfile

    import label_stoplines

    case = _net_case()
    if case is None:
        skip_check("paint_cost_label_stoplines", "west_coast_usa road fixture missing")
        return
    paint, poses = case
    exact = PaintedLanes(paint)
    live = PaintedLanes(paint, deck_work_max=pl._DECK_WORK_MAX)
    lost, flagged, unflagged_lost = 0, 0, 0
    rows = []
    for t, (p, d) in enumerate(poses):
        row = {"t": t, "map": "west_coast_usa", "pos": list(p), "dir": list(d)}
        rows.append(row)
        want = label_stoplines.label_row(exact, row)
        got = label_stoplines.label_row(live, row)
        assert "incomplete" not in want, want
        if _key(got["bars"]) != _key(want["bars"]):
            lost += 1
            unflagged_lost += "incomplete" not in got
            assert set(_key(got["bars"])) <= set(_key(want["bars"])), (p, got, want)
        flagged += "incomplete" in got
    assert lost >= 1, "the case no longer loses a bar under the live budget (fixture changed?)"
    assert unflagged_lost == 0, f"{unflagged_lost} budgeted rows lost bars without being marked incomplete"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (root / "decals.json").write_text(json.dumps(paint), encoding="utf-8")
        assert label_stoplines.main([str(root), "--decals", str(root / "decals.json")]) == 0
        out = [json.loads(x) for x in (root / "stoplines.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert len(out) == len(rows)
    bad = [(r["t"], o) for r, o in zip(rows, out)
           if "incomplete" in o or o["bars"] != label_stoplines.label_row(exact, r)["bars"]]
    print(f"  {len(poses)} poses, {lost} lose bars under the live budget ({flagged} rows flagged), writer exact",
          flush=True)
    assert not bad, f"{len(bad)} written rows are not the exact labels, e.g. {bad[:2]}"


def check_live_caller_budgeted_and_withholds_capped() -> None:
    """r4 Fix 3: the live caller (drive_log.PaintLaneGt, run_vision's tick with --drive-log-gt) loads the paint with
    deck_work_max=_DECK_WORK_MAX; a tick whose gate hit the budget logs no label (None, counted), never a label
    from incomplete paint; the same tick unbudgeted logs the exact label."""
    import types

    from python.collect import road_loader
    from python.debug import drive_log, gt_logger

    paint = [_decal([(x, y, 0.0) for y in range(-20, 81, 5)]) for x in (-1.75, 1.75)]
    paint += [_decal([(x, y, 3.0) for y in range(30, 81, 5)]) for x in (-1.75, 1.75)]
    saved = (pl.load_painted_decals, gt_logger.current_level, road_loader.current_level)
    try:
        pl.load_painted_decals = lambda level, roads=None: paint
        gt_logger.current_level = road_loader.current_level = lambda bng: "west_coast_usa"
        gt = drive_log.PaintLaneGt()
        gt.load(object())
    finally:
        pl.load_painted_decals, gt_logger.current_level, road_loader.current_level = saved
    assert gt._paint is not None and gt._paint.deck_work_max == pl._DECK_WORK_MAX, gt._paint
    vd = types.SimpleNamespace(pos=(0.0, 0.0, 0.25), dir=NORTH, model="")
    exact = drive_log.PaintLaneGt(painted=PaintedLanes(paint))
    want, _ = exact.sample(vd)
    assert want is not None and exact.capped_ticks == 0, want
    for budget in (0, 1, 2, 5):
        capped = drive_log.PaintLaneGt(painted=PaintedLanes(paint, deck_work_max=budget))
        got, _ = capped.sample(vd)
        assert capped._paint.last_deck_capped, budget
        # The withheld value: the incomplete paint does give a centre here, so None is the flag, not a miss.
        raw = drive_log.lane_x_8m_from_paint(PaintedLanes(paint, deck_work_max=budget), vd.pos, vd.dir)
        assert raw is not None, (budget, raw)
        assert got is None and capped.capped_ticks == 1, (budget, got)
    roomy = drive_log.PaintLaneGt(painted=PaintedLanes(paint, deck_work_max=pl._DECK_WORK_MAX))
    got, _ = roomy.sample(vd)
    assert got == want and roomy.capped_ticks == 0, (got, want)


def check_capped_flag_not_stale_on_ungated_calls() -> None:
    """The flag describes the LAST call: after a capped call, a call that runs no gate (z_max_m=None, a pose without
    a z, no paint in the window) is exact and must read not-capped; a cache hit repeats the flag of its call."""
    paint, pos, _ys = _capped_scenes()[1]
    lanes = PaintedLanes(paint, deck_work_max=0)
    lanes.stop_lines_ahead(pos, NORTH)
    assert lanes.last_deck_capped, "scene is not capped at budget 0"
    lanes.stop_lines_ahead(pos, NORTH, z_max_m=None)
    assert not lanes.last_deck_capped, "ungated call reads capped (stale flag)"
    lanes.stop_lines_ahead(pos, NORTH)
    assert lanes.last_deck_capped
    lanes.lane_at(pos[:2], NORTH)
    assert not lanes.last_deck_capped, "pose without z reads capped (stale flag)"
    lanes.masked_cross_paint(pos, NORTH)
    assert lanes.last_deck_capped
    lanes.lane_at((5000.0, 5000.0, 0.0), NORTH)
    assert not lanes.last_deck_capped, "empty window reads capped (stale flag)"
    lanes.lane_at(pos, NORTH)
    lanes.lane_at(pos, NORTH)  # cache hit
    assert lanes.last_deck_capped


CHECKS = [check_cost_real_network, check_budget_keeps_lanes_only_drops, check_matches_reference_real,
          check_rule_edges_match_reference, check_capped_stop_cross_subset_flagged,
          check_offline_default_exact_even_if_live_budget_zero, check_label_stoplines_exact_on_capped_case,
          check_live_caller_budgeted_and_withholds_capped, check_capped_flag_not_stale_on_ungated_calls]
PROPS: list = []

# ------------------------------------------------------------ properties (hypothesis)

if given is not None:
    SET = settings(max_examples=150, deadline=None, derandomize=True,
                   suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])

    def _scene(grade, decks, ramp_at, extra):
        out = []
        for x in (-1.75, 1.75):
            pts = [(x, y, grade * min(y, ramp_at)) for y in range(-40, 81, 4)]
            out.append(_decal(pts))
        for dz, off, ang in decks:
            a = math.radians(ang)
            for o in (off, off + 3.5):
                out.append(_decal([(o * math.cos(a) + s * math.sin(a), -o * math.sin(a) + s * math.cos(a),
                                    dz + grade * min(s, ramp_at)) for s in range(-40, 81, 5)]))
        out += [_decal(d) for d in extra]
        return out

    @SET
    @given(grade=st.floats(-0.2, 0.2), ramp_at=st.floats(-20.0, 60.0),
           decks=st.lists(st.tuples(st.floats(-12.0, 12.0), st.floats(-6.0, 6.0), st.floats(0.0, 90.0)), max_size=3),
           extra=st.lists(st.lists(st.tuples(st.floats(-40, 40), st.floats(-40, 60), st.floats(-6, 6)),
                                   min_size=2, max_size=5), max_size=3),
           x=st.floats(-6.0, 6.0), y=st.floats(-30.0, 60.0), h=st.floats(0.0, 0.42),
           budget=st.integers(0, 400))
    def prop_p6_matches_reference(grade, ramp_at, decks, extra, x, y, h, budget):
        lanes = PaintedLanes(_scene(grade, decks, ramp_at, extra))
        pos = (x, y, grade * min(y, ramp_at) + h)
        idx, got = _mask(lanes, pos, NO_BUDGET)
        want = _Reference(lanes).deck(idx, pos)
        assert np.array_equal(got, want), (int((got != want).sum()), len(idx))
        _idx, small = _mask(lanes, pos, budget)
        assert not (small & ~want).any()
        assert _no_stacked_pair(lanes, idx, small)

    @SET
    @given(grade=st.floats(-0.2, 0.2), ramp_at=st.floats(-20.0, 60.0),
           decks=st.lists(st.tuples(st.floats(-12.0, 12.0), st.floats(-6.0, 6.0), st.floats(0.0, 90.0)), max_size=3),
           bars=st.lists(st.tuples(st.floats(-1.0, 70.0), st.sampled_from((0.0, 4.0)), st.floats(-12.0, 12.0)),
                         min_size=1, max_size=4),
           x=st.floats(-6.0, 6.0), y=st.floats(-30.0, 40.0), h=st.floats(0.0, 0.42),
           budget=st.integers(0, 400))
    def prop_p7_capped_stop_cross_subset(grade, ramp_at, decks, bars, x, y, h, budget):
        paint = _scene(grade, decks, ramp_at, [])
        paint += [_bar(by, by + rise, dz + grade * min(by, ramp_at)) for by, rise, dz in bars]
        pos = (x, y, grade * min(y, ramp_at) + h)
        exact, lanes = PaintedLanes(paint), PaintedLanes(paint, deck_work_max=budget)
        e_stop, e_cross = _key(exact.stop_lines_ahead(pos, NORTH)), _key(exact.masked_cross_paint(pos, NORTH))
        stop, cross = _key(lanes.stop_lines_ahead(pos, NORTH)), _key(lanes.masked_cross_paint(pos, NORTH))
        assert set(stop) <= set(e_stop) and set(cross) <= set(e_cross), (stop, e_stop, cross, e_cross)
        if not lanes.last_deck_capped:
            assert stop == e_stop and cross == e_cross, (stop, e_stop, cross, e_cross)

    PROPS = [prop_p6_matches_reference, prop_p7_capped_stop_cross_subset]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_painted_lanes_cost: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
