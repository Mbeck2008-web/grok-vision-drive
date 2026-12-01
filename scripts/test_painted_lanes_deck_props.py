#!/usr/bin/env python3
"""Painted-lane deck gate at real garage / spiral spacings and on 15-20% ramps (#291). CPU, no BeamNG.

``PaintedLanes`` dropped paint when ``abs(paint z - ego z) > Z_MAX_M`` (3.0,
inclusive, raw ego z). The same two faults as the road snap before #291's
rework: the level 3.00 m up (wcusa spiral 894606 laps, garage 890825 / 890810)
reads 3.0 - ride <= 3.0 and was kept, splitting the ego lane; and raw dz cannot
tell a 20% ramp's own paint 15 m ahead (3 m up) from that level, so the ramp's
paint past 15 m was dropped and the lookaheads went None.

Gate under test: gt_geom's road-surface rule. The car's ground is
``gt_geom.ego_ground_z(z)`` (z - 0.25); paint is on it when ``gt_geom.same_deck``
(strictly within 1.5 m), compared where the paint is, by following the paint
from the car (a ramp, crest or sag keeps its own paint), nearest first, with
paint stacked over / under kept paint dropped.

Properties (hypothesis):
P1 ramp ahead, 15-20% up or down, starting anywhere near the car, nodes 2-10 m,
   ride 0.11-0.42 m: every lookahead is the ego lane (paint ahead kept).
P2 a deck 2.5-12 m above / below (2.5 / 2.9 / 3.0 / 3.1 included), parallel to
   the ego road at any grade in +-20%, with lines that would split the ego lane,
   standalone or joined to the ego road by a ramp (garage): the ego lane, at
   every lookahead (paint on the other deck dropped).
P3 15-20% crest and sag (smooth vertical curves), car anywhere on it, heading
   either way: every lookahead is the ego lane.
P4 overpass / underpass 3.5-30 m at 10-90 deg with its own lines: the ego lane.
P5 no NaN out, and every call is idempotent.
Deterministic: spec (the gate is gt_geom's), seed boundary (strict 1.5 m about
ground), stacked spacings x rides, both decks at one x, y, 20% ramp, a ramp over a flat road at the car's
height, far flat paint after a gap, a ramp painted in gapped pieces, the 1.5 / 1.49 m boundary through a join
and up a ramp, real wcusa spiral 894606 and garage 890825 / 890810 (their edges as paint; oracle = the car's
own road alone).
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep (requirements-dev.txt)
    given = None

from python.debug import gt_geom  # noqa: E402
from python.debug import painted_lanes as pl  # noqa: E402
from python.debug.painted_lanes import LOOKAHEADS_M, PaintedLanes  # noqa: E402

# Spec values, written out so a changed constant fails here.
SPEC_DECK_M = 1.5
SPEC_RIDE_M = 0.25
RIDES = (0.0, 0.11, 0.24, 0.42)
SPACINGS = (2.5, 2.9, 3.0, 3.1)
HALF = 1.75
WANT = (-HALF, HALF)
NORTH, SOUTH = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
WCUSA = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"


def _decal(points, material="line_white"):
    return {"material": material, "nodes": [[float(x), float(y), float(z), 0.2] for x, y, z in points]}


def _ys(y0, y1, step):
    n = max(1, int(math.ceil((y1 - y0) / step)))
    return [y0 + (y1 - y0) * i / n for i in range(n + 1)]


def _pair(z_of_y, y0=-40.0, y1=80.0, step=5.0, xs=(-HALF, HALF)):
    """Two lane lines along +y at ``xs``, height ``z_of_y(y)``."""
    return [_decal([(x, y, z_of_y(y)) for y in _ys(y0, y1, step)]) for x in xs]


def _close(got, want=WANT, tol=0.05):
    return got is not None and abs(got[0] - want[0]) <= tol and abs(got[1] - want[1]) <= tol


def _all_ego(lanes, pos, direction=NORTH):
    got = lanes.lane_at(pos, direction)
    return all(_close(g) for g in got), got


def _ramp(g, y0, curve=10.0):
    """0 up to y0, a parabolic vertical curve over ``curve`` m, then grade g."""
    def z(y):
        if y <= y0:
            return 0.0
        u = y - y0
        if u <= curve:
            return g * u * u / (2.0 * curve)
        return g * curve / 2.0 + g * (u - curve)
    return z


def _profile(g, s1=-20.0, curve=30.0, hold=40.0, crest=True):
    """Smooth z(y): flat, vertical curve up to grade g, hold, then over a crest to -g (or a sag back to 0)."""
    end_up = s1 + curve
    end_hold = end_up + hold
    g2 = -g if crest else 0.0
    curve2 = curve if crest else curve / 2.0
    z_up = g * curve / 2.0
    z_hold = z_up + g * hold

    def z(y):
        if y <= s1:
            return 0.0
        if y <= end_up:
            u = y - s1
            return g * u * u / (2.0 * curve)
        if y <= end_hold:
            return z_up + g * (y - end_up)
        u = min(y - end_hold, curve2)
        out = z_hold + g * u + (g2 - g) * u * u / (2.0 * curve2)
        if y > end_hold + curve2:
            out += g2 * (y - end_hold - curve2)
        return out

    return z, end_hold + curve2 + 20.0


def _stacked(d, up, grade, off, linked, step=5.0):
    """Ego lines at +-1.75 on ``grade``; another deck ``d`` m above / below, parallel, lines at ``off`` and
    ``off + 3.5`` (the one at ``off`` splits the ego lane). ``linked``: the ego lines ramp at 18% from y=60 to the
    other deck and its lines start at the ramp top and run back over the car (a garage)."""
    dz = d if up else -d
    if not linked:
        return _pair(lambda y: grade * y, step=step) + _pair(lambda y: grade * y + dz, step=step, xs=(off, off + 3.5))
    ramp_len = d / 0.18
    top = 60.0 + ramp_len
    out = []
    for x in (-HALF, HALF):
        pts = [(x, y, grade * y) for y in _ys(-40.0, 60.0, step)]
        pts += [(x, y, grade * y + dz * (y - 60.0) / ramp_len) for y in _ys(60.0, top, 2.0)[1:]]
        out.append(_decal(pts))
    out += _pair(lambda y: grade * y + dz, y0=-40.0, y1=top, step=step, xs=(off, off + 3.5))
    return out


# ------------------------------------------------------------ deterministic checks


def check_spec_gate_is_gt_geom() -> None:
    assert gt_geom.DECK_DZ_M == SPEC_DECK_M and gt_geom.EGO_RIDE_M == SPEC_RIDE_M
    assert pl.Z_MAX_M == gt_geom.DECK_DZ_M, pl.Z_MAX_M
    lanes = PaintedLanes(_pair(lambda y: 0.0))
    try:
        lanes.lane_at((0.0, 0.0, 0.0), NORTH, z_max_m=3.0)
    except ValueError:
        pass
    else:
        raise AssertionError("z_max_m=3.0 accepted: a second deck threshold beside gt_geom.DECK_DZ_M")


def check_seed_boundary_ground_referenced() -> None:
    """Flat paint alone: kept iff |paint z - (ego z - 0.25)| < 1.5 (strict), both signs."""
    for dz, ok in ((0.0, True), (1.49, True), (-1.49, True), (1.5, False), (-1.5, False),
                   (1.51, False), (-1.51, False), (2.75, False), (-3.0, False)):
        lanes = PaintedLanes(_pair(lambda y: 10.0))
        got = lanes.lane_at((0.0, 0.0, 10.0 + SPEC_RIDE_M - dz), NORTH)
        assert all(_close(g) for g in got) is ok and (ok or got == [None] * len(LOOKAHEADS_M)), (dz, got)


def check_stacked_measured_spacings() -> None:
    """Decks 2.5 / 2.9 / 3.0 / 3.1 m apart x rides 0-0.42 m x up / down x flat / 20% x standalone / garage-linked."""
    bad = []
    for d in SPACINGS:
        for up in (True, False):
            for grade in (0.0, 0.2, -0.2):
                for linked in (False, True):
                    lanes = PaintedLanes(_stacked(d, up, grade, -0.5, linked))
                    for h in RIDES:
                        ok, got = _all_ego(lanes, (0.0, 0.0, h))
                        if not ok:
                            bad.append((d, up, grade, linked, h, got))
    assert not bad, f"{len(bad)} wrong lanes, e.g. {bad[:2]}"


def check_same_xy_each_deck() -> None:
    """One map, two flat decks 3.00 m apart with offset lines, calls alternating between them at one x, y:
    each deck's own lane every time (no state leaks from the previous call's deck)."""
    lanes = PaintedLanes(_pair(lambda y: 0.0) + _pair(lambda y: 3.0, xs=(-0.75, 2.75)))
    upper = [(-0.75, 2.75)] * len(LOOKAHEADS_M)
    for _ in range(2):
        for h in RIDES:
            got_lo = lanes.lane_at((0.0, 0.0, h), NORTH)
            got_hi = lanes.lane_at((0.0, 0.0, 3.0 + h), NORTH)
            assert all(_close(g) for g in got_lo), ("lower", h, got_lo)
            assert all(_close(g, u) for g, u in zip(got_hi, upper)), ("upper", h, got_hi)


def check_ramp_20pct_paint_ahead_kept() -> None:
    """20% ramp from the car, up and down, either heading: paint at 5-30 m ahead (1-6 m away in z) is the ego lane."""
    for g in (0.2, -0.2, 0.15, -0.15):
        lanes = PaintedLanes(_pair(_ramp(g, 0.0, curve=2.0)))
        for h in RIDES:
            ok, got = _all_ego(lanes, (0.0, 0.0, h))
            assert ok, (g, h, got)
        # Same ramp driven the other way: coming down (or up) towards y = 0.
        lanes = PaintedLanes(_pair(lambda y, g=g: g * min(0.0, y)))
        for h in RIDES:
            ok, got = _all_ego(lanes, (0.0, 0.0, h), SOUTH)  # vehicle frame: the same pair, mirrored
            assert ok, (g, h, got)


def check_ramp_over_flat_road_ahead() -> None:
    """20% ramp from the car; 16 m+ ahead a flat road at the car's own height runs under it, lines inside the ego
    lane. The ramp (reached along the paint) is the ego road; the road under it is another deck there."""
    under = _pair(lambda y: 0.0, y0=16.0, y1=80.0, xs=(-0.5, 3.0))
    lanes = PaintedLanes(_pair(_ramp(0.2, 0.0, curve=2.0)) + under)
    for h in RIDES:
        ok, got = _all_ego(lanes, (0.0, 0.0, h))
        assert ok, (h, got)


def check_far_flat_paint_without_a_join_kept() -> None:
    """Flat, same height as the car, but the lines resume 12 m after a gap (no paint within JOIN_M, the far
    piece > SEARCH_M from the car): still the ego's surface, as on main."""
    lanes = PaintedLanes(_pair(lambda y: 0.0, y0=-40.0, y1=2.0) + _pair(lambda y: 0.0, y0=14.0, y1=80.0))
    for h in RIDES:
        want = lanes.lane_at((0.0, 0.0, h), NORTH, z_max_m=None)
        got = lanes.lane_at((0.0, 0.0, h), NORTH)
        assert got == want and all(_close(g) for g in got[2:]), (h, got, want)


def check_gapped_ramp_pieces_kept() -> None:
    """20% ramp painted as separate pieces 3 m apart: each piece is reached across the gap (within JOIN_M)."""
    z = _ramp(0.2, 0.0, curve=2.0)
    decals = []
    for y0 in range(-40, 80, 8):  # 5 m of paint, 3 m gap
        decals += _pair(z, y0=float(y0), y1=float(y0 + 5), step=1.0)
    lanes = PaintedLanes(decals)
    ys = (2.0, 10.0, 20.0, 28.0)  # on paint (the walker's own gap handling is not under test here)
    for h in RIDES:
        want = PaintedLanes(decals).lane_at((0.0, 0.0, h), NORTH, ys, z_max_m=None)
        got = lanes.lane_at((0.0, 0.0, h), NORTH, ys)
        assert got == want and all(_close(g) for g in got), (h, got, want)


def check_join_and_stack_boundary() -> None:
    """Another deck exactly DECK_DZ_M (1.5 m) off the car's ground is another deck: as a seed, through a join to the
    ego's paint 1.25 m away, or reached up a ramp and stacked over the ego's paint. 1.49 m is the same deck."""
    def linked_exact(d):  # 2-node ramps (no spline overshoot), so the heights at the boundary are exact
        top = 60.0 + d / 0.18
        return (_pair(lambda y: 0.0, y1=60.0) + [_decal([(x, 60.0, 0.0), (x, top, d)]) for x in (-HALF, HALF)]
                + _pair(lambda y: d, y0=-40.0, y1=top, xs=(-0.5, 3.0)))

    for linked in (False, True):
        for d, other in ((1.5, False), (1.49, True)):
            lanes = PaintedLanes(linked_exact(d) if linked else _stacked(d, True, 0.0, -0.5, False))
            got = lanes.lane_at((0.0, 0.0, SPEC_RIDE_M), NORTH)
            if other:
                assert got[0] is not None and abs(got[0][0] + 0.5) < 0.05, (linked, d, got)
            else:
                assert all(_close(g) for g in got), (linked, d, got)


def _wcusa_edges(*ids):
    if not WCUSA.exists():
        return None
    net = json.load(gzip.open(WCUSA))["road_network"]
    return {rid: (net.get(f"{rid}.0") or net.get(rid))["edges"] for rid in ids}


def _edge_paint(edges, lo=0, hi=None):
    e = edges[lo:hi]
    return [_decal([tuple(p[k]) for p in e]) for k in ("left", "right")]


def _poses(edges, every=3):
    out = []
    for i in range(1, len(edges) - 1, every):
        m0, m1 = edges[i - 1]["middle"], edges[i + 1]["middle"]
        d = (m1[0] - m0[0], m1[1] - m0[1], 0.0)
        if math.hypot(d[0], d[1]) > 1e-3:
            out.append((i, edges[i]["middle"], d))
    return out


def check_spiral_894606_own_lap() -> None:
    """Real spiral (laps 3.000 m apart, 16-20% ramps): lanes on the whole spiral == the car's own +-40 m alone."""
    edges = _wcusa_edges("894606")
    if edges is None:
        skip_check("paint_spiral_894606", "west_coast_usa road fixture missing")
        return
    e = edges["894606"]
    full = PaintedLanes(_edge_paint(e))
    s = [0.0]
    for a, b in zip(e, e[1:]):
        s.append(s[-1] + math.hypot(b["middle"][0] - a["middle"][0], b["middle"][1] - a["middle"][1]))
    bad, valid, n = [], 0, 0
    for i, m, d in _poses(e):
        lo = next(k for k in range(len(e)) if s[k] >= s[i] - 40.0)
        hi = next((k for k in range(len(e)) if s[k] > s[i] + 40.0), len(e))
        own = PaintedLanes(_edge_paint(e, lo, hi))
        for h in RIDES:
            pos = (m[0], m[1], m[2] + h)
            want, got = own.lane_at(pos, d, z_max_m=None), full.lane_at(pos, d)
            n += 1
            valid += want[0] is not None
            if want != got:
                bad.append((i, round(m[2], 2), h, want, got))
    assert valid > n // 2, (valid, n)
    assert not bad, f"{len(bad)} of {n} spiral poses differ from the own lap alone, e.g. {bad[:2]}"


def check_garage_890825_vs_890810() -> None:
    """Real garage levels 3.00 m apart: ego on 890825 (97.36 + h) gets 890825's lane, never 890810's paint."""
    edges = _wcusa_edges("890825", "890810")
    if edges is None:
        skip_check("paint_garage_890825", "west_coast_usa road fixture missing")
        return
    lo, hi = edges["890825"], edges["890810"]
    full, own = PaintedLanes(_edge_paint(lo) + _edge_paint(hi)), PaintedLanes(_edge_paint(lo))
    bad, valid, n = [], 0, 0
    for _i, m, d in _poses(lo, every=1):
        for sgn in (1.0, -1.0):
            dd = (sgn * d[0], sgn * d[1], 0.0)
            for h in RIDES:
                pos = (m[0], m[1], m[2] + h)
                want, got = own.lane_at(pos, dd, z_max_m=None), full.lane_at(pos, dd)
                n += 1
                valid += want[0] is not None
                if want != got:
                    bad.append((m, sgn, h, want, got))
    assert valid > 0, (valid, n)
    assert not bad, f"{len(bad)} of {n} garage poses differ from 890825 alone, e.g. {bad[:2]}"


CHECKS = [
    check_spec_gate_is_gt_geom,
    check_seed_boundary_ground_referenced,
    check_stacked_measured_spacings,
    check_same_xy_each_deck,
    check_ramp_20pct_paint_ahead_kept,
    check_ramp_over_flat_road_ahead,
    check_far_flat_paint_without_a_join_kept,
    check_gapped_ramp_pieces_kept,
    check_join_and_stack_boundary,
    check_spiral_894606_own_lap,
    check_garage_890825_vs_890810,
]


# ------------------------------------------------------------ properties

PROPS: list = []

if given is not None:
    SET = settings(max_examples=150, deadline=None, derandomize=True,
                   suppress_health_check=[HealthCheck.too_slow])
    rides = st.floats(0.11, 0.42)
    seps = st.one_of(st.sampled_from(SPACINGS), st.floats(2.5, 12.0))

    @SET
    @given(g=st.floats(0.15, 0.20), down=st.booleans(), y0=st.floats(-10.0, 4.0), step=st.sampled_from([2.0, 5.0, 10.0]),
           h=rides)
    def prop_p1_ramp_paint_ahead_kept(g, down, y0, step, h):
        z = _ramp(-g if down else g, y0)
        lanes = PaintedLanes(_pair(z, step=step))
        ok, got = _all_ego(lanes, (0.0, 0.0, z(0.0) + h))
        assert ok, got

    @SET
    @given(d=seps, up=st.booleans(), grade=st.floats(-0.20, 0.20), off=st.floats(-1.5, -0.2), linked=st.booleans(),
           h=rides, y=st.floats(-10.0, 10.0))
    def prop_p2_other_deck_dropped(d, up, grade, off, linked, h, y):
        lanes = PaintedLanes(_stacked(d, up, grade, off, linked))
        ok, got = _all_ego(lanes, (0.0, y, grade * y + h))
        assert ok, got

    @SET
    @given(g=st.floats(0.15, 0.20), crest=st.booleans(), step=st.sampled_from([2.0, 5.0, 10.0]),
           frac=st.floats(0.0, 1.0), h=rides, south=st.booleans())
    def prop_p3_crest_sag_kept(g, crest, step, frac, h, south):
        z, length = _profile(g, crest=crest)
        lanes = PaintedLanes(_pair(z, y0=-60.0, y1=length + 40.0, step=step))
        y = -20.0 + frac * (length + 20.0)
        ok, got = _all_ego(lanes, (0.0, y, z(y) + h), SOUTH if south else NORTH)
        assert ok, got

    @SET
    @given(d=st.floats(3.5, 30.0), ang=st.floats(10.0, 90.0), up=st.booleans(), h=rides, yc=st.floats(-5.0, 35.0))
    def prop_p4_overpass(d, ang, up, h, yc):
        a = math.radians(ang)
        own = _pair(lambda y: 0.0)
        zo = d if up else -d
        other = []
        for off in (-0.3, 3.2):  # the overpass's own lines, one through the ego lane
            pts = [(off + s * math.cos(a), yc + s * math.sin(a), zo) for s in range(-60, 61, 10)]
            other.append(_decal(pts))
        ok, got = _all_ego(PaintedLanes(own + other), (0.0, 0.0, h))
        assert ok, got

    @SET
    @given(decals=st.lists(st.lists(st.tuples(st.floats(-40, 40), st.floats(-40, 40), st.floats(-10, 10)),
                                    min_size=2, max_size=6), min_size=1, max_size=4),
           x=st.floats(-40, 40), y=st.floats(-40, 40), z=st.one_of(st.none(), st.floats(-12, 12)),
           ang=st.floats(0.0, 6.283))
    def prop_p5_finite_idempotent(decals, x, y, z, ang):
        lanes = PaintedLanes([_decal(d) for d in decals])
        pos = (x, y) if z is None else (x, y, z)
        dr = (math.cos(ang), math.sin(ang), 0.0)
        a, b = lanes.lane_at(pos, dr), lanes.lane_at(pos, dr)
        assert a == b
        for g in a:
            assert g is None or all(math.isfinite(v) for v in g), a
        assert lanes.stop_lines_ahead(pos, dr) == lanes.stop_lines_ahead(pos, dr)
        assert lanes.masked_cross_paint(pos, dr) == lanes.masked_cross_paint(pos, dr)

    PROPS = [prop_p1_ramp_paint_ahead_kept, prop_p2_other_deck_dropped, prop_p3_crest_sag_kept, prop_p4_overpass,
             prop_p5_finite_idempotent]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_painted_lanes_deck_props: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
