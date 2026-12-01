#!/usr/bin/env python3
"""Painted-lane deck gate: bounded cost per call, same masks as the unbounded search (#291). CPU, no BeamNG.

``PaintedLanes._ego_deck`` (the deck gate behind ``lane_at``, ``stop_lines_ahead``
and ``masked_cross_paint``) runs inside the live tick with ``--drive-log-gt``
(``run_vision`` -> ``PaintLaneGt.sample`` -> ``lane_at``). At ca5cb5e it grew a
nearest-first search over the whole 125 m window per call and filled per-segment
join / stack geometry on first use: on west_coast_usa's road network as paint
(Skeptic's probe) p99 238 ms, max 4.1 s per call. The gate now builds that
geometry at load and bounds the search (``_DECK_WORK_MAX``).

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
  CONFLICT_CELL_M cells, Dijkstra over the window), written out here, on real
  dense / spiral / garage poses.
P6 (hypothesis): random scenes (ego road with a ramp, up to 3 decks -12..12 m off it at any
   angle, random paint): without the budget the mask is the reference's; with any budget it is a
   subset of it and no two kept segments are stacked.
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
    lanes = PaintedLanes(paint)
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
    idx = _window(lanes, pos)
    old = getattr(pl, "_DECK_WORK_MAX", None)
    if budget is not None:
        pl._DECK_WORK_MAX = budget
    try:
        lanes._last_deck = None
        return idx, lanes._ego_deck(idx, pos)
    finally:
        if budget is not None:
            pl._DECK_WORK_MAX = old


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
        best[seed] = dist[seed] + np.where(dist[seed] <= pl.SEARCH_M, 0.0, pl._FAR_ARC_M)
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
    budget = getattr(pl, "_DECK_WORK_MAX", None)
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
    assert budget is not None, "the deck gate has no per-call budget (_DECK_WORK_MAX)"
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
        old = getattr(pl, "_DECK_WORK_MAX", None)
        lanes._last_deck = None
        got = lanes.lane_at(p, d)
        capped += old is not None and lanes.last_deck_work >= old
        pl._DECK_WORK_MAX = NO_BUDGET
        try:
            lanes._last_deck = None
            want = lanes.lane_at(p, d)
        finally:
            pl._DECK_WORK_MAX = old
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
        lanes = PaintedLanes(paint)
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


CHECKS = [check_cost_real_network, check_budget_keeps_lanes_only_drops, check_matches_reference_real,
          check_rule_edges_match_reference]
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

    PROPS = [prop_p6_matches_reference]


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
