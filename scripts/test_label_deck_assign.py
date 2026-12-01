#!/usr/bin/env python3
"""Which deck is the ego on: garage / spiral levels 3.0 m apart (labels only, CPU, no BeamNG).

Measured on the repo road fixture (tests/fixtures/roads/west_coast_usa.json.gz;
gvd-research-data-labels.md section 1): spiral ramp 894606 laps 3.0 m apart
(85.29 / 88.29 at (-703.08, 734.47)); garage 890825 (97.36) under 890810
(100.36) at (-1468.95, -937.88). The state ``pos`` is the ref node, p50
+0.11 / +0.24 m, p95 +0.32 / +0.42 m above the nav surface.

#291 (gvd/label-z-gate fdf8a20) gates ``|road z - ref z| <= 3.0``: on level k
the level above is 3.0 - h < 3.0 away, so it is "the same deck" and, closer
in plan, it is the snap. painted_lanes keeps paint with |mid z - ref z| <= 3.0
(level above kept, paint 20 m up a 20% ramp dropped); signal_labels and
occ_map_labels have no z gate. Every test below fails on fdf8a20.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import junction_grade as jg  # noqa: E402
from python.collect.signal_labels import labels_from_signals  # noqa: E402
from python.debug import gt_geom  # noqa: E402
from python.debug.gt_geom import RoadFollow, RoadPoly, parse_road_edges  # noqa: E402
from python.debug.painted_lanes import PaintedLanes  # noqa: E402
from python.train.occ_map_labels import MapRoad, build_map_labels  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
H_MEASURED = (0.0, 0.11, 0.24, 0.42)  # ref node above the nav surface: 0, p50 x2, p95 max
_NET: dict | None = None


def _net() -> dict:
    global _NET
    if _NET is None:
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
            _NET = json.load(fh)["road_network"]
    return _NET


def _road(rid: str) -> RoadPoly:
    road = parse_road_edges(rid, _net()[rid]["edges"])
    assert road is not None and road.z is not None, rid
    return road


def _crossing(ra: RoadPoly, rb: RoadPoly, near_xy, min_gap: int = 0):
    """Plan crossing of a segment of ``ra`` and one of ``rb`` closest to ``near_xy``.

    Returns (xy, (seg_a, z_a, unit_a), (seg_b, z_b, unit_b)). Same road twice:
    segments ``min_gap`` or more apart (another lap).
    """
    best = None
    for i in range(len(ra.xy) - 1):
        p1, p2 = np.array(ra.xy[i]), np.array(ra.xy[i + 1])
        for j in range(len(rb.xy) - 1):
            if ra is rb and abs(i - j) < min_gap:
                continue
            q1, q2 = np.array(rb.xy[j]), np.array(rb.xy[j + 1])
            d1, d2 = p2 - p1, q2 - q1
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-9:
                continue
            w = q1 - p1
            t = (w[0] * d2[1] - w[1] * d2[0]) / den
            u = (w[0] * d1[1] - w[1] * d1[0]) / den
            if not (0 <= t <= 1 and 0 <= u <= 1):
                continue
            xy = p1 + t * d1
            dist = float(np.hypot(*(xy - np.asarray(near_xy))))
            za = ra.z[i] + t * (ra.z[i + 1] - ra.z[i])
            zb = rb.z[j] + u * (rb.z[j + 1] - rb.z[j])
            cand = (dist, xy, (i, za, d1 / np.linalg.norm(d1)), (j, zb, d2 / np.linalg.norm(d2)))
            if best is None or cand[0] < best[0]:
                best = cand
    assert best is not None and best[0] < 1.0, best
    return best[1], best[2], best[3]


def _snaps(roads, x, y, heading, z):
    gt_geom._GRID_CACHE.clear()  # label_edge caches on id(roads); fresh lists per call here
    out = [
        ("project_road", gt_geom.project_road(roads, x, y, heading, z=z)),
        ("_acquire", gt_geom._acquire(roads, x, y, heading, z=z)),
        ("project_follow", gt_geom.project_follow(roads, x, y, heading, RoadFollow(), z=z)),
    ]
    gt_geom._GRID_CACHE.clear()
    out.append(("follow_label", gt_geom.follow_label(roads, x, y, heading, RoadFollow(), z=z)[0]))
    return out


def _sub(road: RoadPoly, lo: int, hi: int, rid: str) -> RoadPoly:
    return RoadPoly(rid, list(road.xy[lo:hi + 1]), road.width_m, lanes=road.lanes, z=list(road.z[lo:hi + 1]))


# ------------------------------------------------------------------ real map geometry


def test_spiral_894606_upper_lap_rejected() -> None:
    """Ego on the 85.29 lap at the plan crossing with the 88.29 lap overhead (3.0 m)."""
    spiral = _road("894606.0")
    xy, a, b = _crossing(spiral, spiral, (-703.08, 734.47), min_gap=40)
    lo, hi = (a, b) if a[1] < b[1] else (b, a)
    assert abs((hi[1] - lo[1]) - 3.0) < 0.05, (lo[1], hi[1])  # the measured spacing
    lap_lo = _sub(spiral, max(0, lo[0] - 15), lo[0] + 16, "lap_lo")
    lap_hi = _sub(spiral, max(0, hi[0] - 15), hi[0] + 16, "lap_hi")
    # On the upper lap's centreline 0.5 m past the crossing: inside the lower lap
    # (4.0 m wide), and closer in plan to the upper one.
    x, y = (xy + 0.5 * hi[2]).tolist()
    heading = math.atan2(lo[2][1], lo[2][0])
    for h in H_MEASURED:
        z = lo[1] + h
        for name, hit in _snaps([lap_hi, lap_lo], x, y, heading, z):
            assert hit is not None and hit.road_id == "lap_lo", (h, name, hit and hit.road_id)
        assert gt_geom.project_road([lap_hi], x, y, heading, z=z) is None, h
        # The whole self-stacked road: the hit is the lower lap's, not the upper's.
        whole = gt_geom.project_road([spiral], x, y, heading, z=z)
        want = gt_geom.project_road([lap_lo], x, y, heading, z=z)
        assert whole is not None and want is not None, h
        assert abs(whole.offset_m - want.offset_m) < 1e-6 and abs(whole.dist_m - want.dist_m) < 1e-6, h
    # The car on the upper lap still gets the upper lap.
    for h in H_MEASURED:
        hit = gt_geom.project_road([lap_hi, lap_lo], x, y, heading, z=hi[1] + h)
        assert hit is not None and hit.road_id == "lap_hi", h


def test_garage_890825_vs_890810() -> None:
    """Ego on level 890825 (97.36) under 890810 (100.36), closer in plan to 890810."""
    low, high = _road("890825.0"), _road("890810.0")
    xy, a, b = _crossing(low, high, (-1468.95, -937.88))
    assert abs((b[1] - a[1]) - 3.0) < 0.05, (a[1], b[1])
    x, y = (xy + 0.5 * b[2]).tolist()
    heading = math.atan2(a[2][1], a[2][0])
    for h in H_MEASURED:
        for name, hit in _snaps([high, low], x, y, heading, a[1] + h):
            assert hit is not None and hit.road_id == "890825.0", (h, name, hit and hit.road_id)
        assert gt_geom.project_road([high], x, y, heading, z=a[1] + h) is None, h
        hit = gt_geom.project_road([high, low], x, y, heading, z=b[1] + h)
        assert hit is not None and hit.road_id == "890810.0", h


# ------------------------------------------------------------------ synthetic decks


def _flat(rid, z0, y, n=11, step=10.0, width=8.0):
    return RoadPoly(rid, [(i * step, y) for i in range(n)], width, z=[z0] * n)


def test_synthetic_decks_spacing_x_ref_height() -> None:
    """Decks 2.5 / 2.9 / 3.0 / 3.1 m apart x ref height 0 / 0.24 / 0.42: own deck always wins."""
    for s in (2.5, 2.9, 3.0, 3.1):
        for h in (0.0, 0.24, 0.42):
            low, up = _flat("low", 0.0, 0.0), _flat("up", s, 0.6)
            for name, hit in _snaps([up, low], 50.0, 0.5, 0.0, h):
                assert hit is not None and hit.road_id == "low", (s, h, name, hit and hit.road_id)
            for name, hit in _snaps([low, up], 50.0, 0.1, 0.0, s + h):
                assert hit is not None and hit.road_id == "up", (s, h, name, hit and hit.road_id)
            assert gt_geom.project_road([up], 50.0, 0.5, 0.0, z=h) is None, (s, h)
            assert gt_geom.project_road([low], 50.0, 0.1, 0.0, z=s + h) is None, (s, h)


def _edges(pts, w=8.0):
    return [{"left": [x, y + w / 2, z], "right": [x, y - w / 2, z], "middle": [x, y, z]} for x, y, z in pts]


def _edges_y(pts, w=8.0):
    return [{"left": [x - w / 2, y, z], "right": [x + w / 2, y, z], "middle": [x, y, z]} for x, y, z in pts]


def test_junction_levels_2p5_to_3p1_never_merge() -> None:
    """A garage road ending s m over a through road is no junction; the car under it is not inside."""
    for s in (2.5, 2.9, 3.0, 3.1):
        net = {
            "low": {"edges": _edges([(float(x), 0.0, 0.0) for x in range(0, 201, 20)]), "drivability": "1"},
            "side": {"edges": _edges_y([(100.0, 2.0 + t, s) for t in range(0, 101, 20)]), "drivability": "1"},
        }
        g = jg.graph_from_network(net)
        assert not g.junctions(), (s, g.junctions())
        same = {
            "low": net["low"],
            "side": {"edges": _edges_y([(100.0, 2.0 + t, 0.0) for t in range(0, 101, 20)]), "drivability": "1"},
        }
        g0 = jg.graph_from_network(same)
        assert len(g0.junctions()) == 1, s
        # A pose on the upper level (s + h) drives along over the T: not inside it.
        for h in (0.0, 0.24, 0.42):
            rows = [{"pos": [float(x), 0.0, s + h], "heading_rad": 0.0} for x in range(0, 201, 2)]
            assert jg.crossings(rows, g0) == [], (s, h)
            rows = [{"pos": [float(x), 0.0, h], "heading_rad": 0.0} for x in range(0, 201, 2)]
            assert len(jg.crossings(rows, g0)) == 1, (s, h)


def test_nearest_deck_keeps_own_road_on_coarse_vertical_curve() -> None:
    """Only road under the car, its nav z 1.8 m off (wcusa node off-chord max 1.70 m + h): still the snap."""
    from python.debug import deck

    road = _flat("r", 0.0, 0.0)
    for dz in (1.6, 1.8, -1.6):
        for name, hit in _snaps([road], 50.0, 0.5, 0.0, dz + deck.H_REF_M):
            assert hit is not None and hit.road_id == "r", (dz, name)
    # ...but with a second deck nearer in z under the car, that one is the deck.
    up = _flat("up", 3.0, 0.6)
    hit = gt_geom.project_road([road, up], 50.0, 0.5, 0.0, z=1.8 + deck.H_REF_M)
    assert hit is not None and hit.road_id == "up"
    assert deck.DECK_SAME_M == 1.5 and deck.surface_z(1.0) == 1.0 - deck.H_REF_M


# ------------------------------------------------------------------ painted lanes


def _paint(x, z_of_y, y0=-20.0, y1=70.0, step=5.0):
    ys = np.arange(y0, y1 + 1e-9, step)
    return {"material": "line_white", "nodes": [[x, float(y), float(z_of_y(y)), 0.2] for y in ys]}


def test_painted_20pct_ramp_keeps_lookahead() -> None:
    """20% ramp (894606 max grade 20.3%): paint 20 / 30 m ahead is 4 / 6 m up and still the lane."""
    for h in (0.0, 0.24, 0.42):
        lanes = PaintedLanes([_paint(-1.75, lambda y: 0.2 * y), _paint(1.75, lambda y: 0.2 * y)])
        got = lanes.lane_at([0.0, 0.0, h], [0.0, 1.0, 0.0])
        assert all(g is not None and abs(g[0] + 1.75) < 0.05 and abs(g[1] - 1.75) < 0.05 for g in got), (h, got)
        # Going down the same ramp.
        got = lanes.lane_at([0.0, 40.0, 8.0 + h], [0.0, -1.0, 0.0])
        assert all(g is not None for g in got), (h, got)


def test_painted_garage_level_above_ignored() -> None:
    """Flat garage level 3.0 m up, its lines 1 m left of ours: never in the lane."""
    for s in (2.5, 3.0):
        for h in (0.0, 0.24, 0.42):
            decals = [_paint(-1.75, lambda y: 0.0), _paint(1.75, lambda y: 0.0),
                      _paint(-0.75, lambda y, s=s: s), _paint(2.75, lambda y, s=s: s), _paint(0.5, lambda y, s=s: s)]
            got = PaintedLanes(decals).lane_at([0.0, 0.0, h], [0.0, 1.0, 0.0])
            assert all(g is not None and abs(g[0] + 1.75) < 0.05 and abs(g[1] - 1.75) < 0.05 for g in got), (s, h, got)


def test_paint_walk_stops_before_next_spiral_lap() -> None:
    """Continuity on the real 894606 centreline (as paint): the lap above is reachable along
    the surface (~75 m round), so only the walk budget keeps it out. Lap below / own lap ahead kept."""
    from python.debug import deck
    from python.debug.painted_lanes import DECK_WALK_M, SEARCH_M, LANE_MAX_M

    spiral = _road("894606.0")
    xy, a, b = _crossing(spiral, spiral, (-703.08, 734.47), min_gap=40)
    lo, hi = (a, b) if a[1] < b[1] else (b, a)
    P = np.array([(x, y, z) for (x, y), z in zip(spiral.xy, spiral.z)], dtype=np.float64)
    A, B = P[:-1], P[1:]
    for h in (0.0, 0.24, 0.42):
        keep = deck.continuous_mask(A, B, (float(xy[0]), float(xy[1])), deck.ego_deck(lo[1] + h),
                                    seed_m=SEARCH_M, join_m=LANE_MAX_M, budget_m=DECK_WALK_M)
        mid_z = 0.5 * (A[:, 2] + B[:, 2])
        plan = np.hypot(0.5 * (A[:, 0] + B[:, 0]) - xy[0], 0.5 * (A[:, 1] + B[:, 1]) - xy[1])
        overhead = (np.abs(mid_z - hi[1]) < 0.5) & (plan < 8.0)
        assert overhead[hi[0]] and overhead.sum() >= 4, int(overhead.sum())
        assert keep[lo[0]], h
        assert not keep[overhead].any(), (h, np.flatnonzero(keep & overhead))  # the lap 3.0 m over the car
        assert keep.sum() >= 30, (h, int(keep.sum()))  # ~0.95 m nodes: >= 30 m of own lap
    assert deck.same_deck(1.5, 0.0) and not deck.same_deck(1.5 + 1e-6, 0.0)  # inclusive boundary


# ------------------------------------------------------------------ signals


def test_signal_above_clip015_tunnel_not_assigned() -> None:
    """Tunnel 892726 under surface road 895357 (10.5 m, gvd-label-audit.md): a light up there is not the ego's."""
    tunnel, surface = _road("892726.0"), _road("895357.0")
    xy, a, b = _crossing(tunnel, surface, (-473.81, -242.65))  # the one plan crossing
    low, high = (a, b) if a[1] < b[1] else (b, a)
    assert high[1] - low[1] > 9.0, (low[1], high[1])
    ego_dir = [float(low[2][0]), float(low[2][1]), 0.0]
    for h in (0.11, 0.24, 0.42):
        ego = [float(xy[0]), float(xy[1]), float(low[1] + h)]
        for ahead in (0.0, 10.0, 25.0):
            p = xy + ahead * low[2]
            above = {"instance": "trafficLight 1", "pos": {"x": float(p[0]), "y": float(p[1]), "z": float(high[1])},
                     "state": "redTrafficLight"}
            own = dict(above, pos={"x": float(p[0]), "y": float(p[1]), "z": float(low[1])})
            assert labels_from_signals({"a": [above]}, ego, ego_dir) == [], (h, ahead)
            got = labels_from_signals({"a": [own]}, ego, ego_dir)
            assert len(got) == 1 and got[0]["cls"] == "traffic_light", (h, ahead, got)
    # Light 30 m up a 20% grade on the ego's own road (6 m up): kept.
    ego = [0.0, 0.0, 0.24]
    ramp = {"instance": "trafficLight 2", "pos": {"x": 0.0, "y": 30.0, "z": 6.0}, "state": "greenTrafficLight"}
    assert len(labels_from_signals([ramp], ego, [0.0, 1.0, 0.0])) == 1


# ------------------------------------------------------------------ occupancy


def test_occ_no_drivable_cells_from_another_deck() -> None:
    """Ego on the lower garage level (ego frame: own road at z = -h): upper roads add no drivable cell."""
    for s in (2.5, 3.0):
        for h in (0.0, 0.24, 0.42):
            own = MapRoad(np.array([[0.0, -20.0], [0.0, 80.0]]), 6.0, np.array([-h, -h]))
            # upper level: one road crossing over ours, one beside it (not connected), 3 m up
            ys = np.arange(-25.0, 25.01, 2.0)
            cross = MapRoad(np.stack([ys, np.full_like(ys, 20.0)], 1), 6.0, np.full(len(ys), s - h))
            beside = MapRoad(np.array([[12.0, -20.0], [12.0, 80.0]]), 6.0, np.array([s - h, s - h]))
            alone = build_map_labels([own])
            got = build_map_labels([own, cross, beside])
            extra = np.setdiff1d(got.drivable_keys, alone.drivable_keys)
            assert extra.size == 0, (s, h, extra.size)
            assert np.array_equal(got.drivable_keys, alone.drivable_keys), (s, h)
            # The same upper roads on the ego's deck do add cells.
            cross0 = MapRoad(cross.xy, 6.0, np.full(len(ys), -h))
            assert np.setdiff1d(build_map_labels([own, cross0]).drivable_keys, alone.drivable_keys).size > 0
    # A 20% ramp ahead (ego frame flat while on it; world-z ramp from a flat approach) stays drivable.
    ramp = MapRoad(np.array([[0.0, -12.0], [0.0, 0.0], [0.0, 50.0]]), 6.0, np.array([-0.24, -0.24, 10.0 - 0.24]))
    flat = MapRoad(ramp.xy, 6.0, None)
    assert np.array_equal(build_map_labels([ramp]).drivable_keys, build_map_labels([flat]).drivable_keys)


# ------------------------------------------------------------------ 2-D fallback


def test_missing_z_falls_back_to_2d() -> None:
    """None / NaN / inf ego z: every labeler gives its 2-D answer (#291 fallback kept)."""
    low, up = _flat("low", 0.0, 0.0), _flat("up", 3.0, 0.6)
    ref = gt_geom.project_road([low, up], 50.0, 0.5, 0.0)
    for bad in (None, float("nan"), float("inf")):
        assert gt_geom.project_road([low, up], 50.0, 0.5, 0.0, z=bad) == ref, bad
        got = _snaps([low, up], 50.0, 0.5, 0.0, bad)
        want = _snaps([low, up], 50.0, 0.5, 0.0, None)
        assert [(n, g and g.road_id) for n, g in got] == [(n, g and g.road_id) for n, g in want], bad
    decals = [_paint(-1.75, lambda y: 0.0), _paint(1.75, lambda y: 0.0), _paint(-0.75, lambda y: 3.0)]
    lanes = PaintedLanes(decals)
    flat2d = lanes.lane_at([0.0, 0.0], [0.0, 1.0, 0.0])
    for bad in (None, float("nan"), float("inf")):
        assert lanes.lane_at([0.0, 0.0, bad], [0.0, 1.0, 0.0]) == flat2d, bad
    sig = {"instance": "stop 1", "pos": {"x": 0.0, "y": 10.0, "z": 50.0}, "state": "basicStop"}
    for bad in (None, float("nan")):
        assert len(labels_from_signals([sig], [0.0, 0.0, bad], [0.0, 1.0, 0.0])) == 1, bad
    nz = dict(sig, pos={"x": 0.0, "y": 10.0})
    assert len(labels_from_signals([nz], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])) == 1
    own = MapRoad(np.array([[0.0, -20.0], [0.0, 80.0]]), 6.0, None)
    up2 = MapRoad(np.array([[12.0, -20.0], [12.0, 80.0]]), 6.0, None)
    both = build_map_labels([own, up2]).drivable_keys
    assert np.setdiff1d(both, build_map_labels([own]).drivable_keys).size > 0  # no z: 2-D, kept
    rows = [{"pos": [float(x), 0.0, float("nan")], "heading_rad": 0.0} for x in range(0, 201, 2)]
    net = {
        "low": {"edges": _edges([(float(x), 0.0, 0.0) for x in range(0, 201, 20)]), "drivability": "1"},
        "side": {"edges": _edges_y([(100.0, 2.0 + t, 0.0) for t in range(0, 101, 20)]), "drivability": "1"},
    }
    assert len(jg.crossings(rows, jg.graph_from_network(net))) == 1


def test_prop_random_stacks_pick_true_deck() -> None:
    """Hypothesis (dev-only dep): spacing 2.5-12 m, grade 0-25%, ref height 0-0.5 m -> the true deck."""
    try:
        from hypothesis import HealthCheck, given, settings
        from hypothesis import strategies as st
    except ImportError:  # requirements-dev.txt; same skip as test_label_z_props
        from gvd_test_env import skip_check

        skip_check("deck_assign_props", "hypothesis not installed (dev-only dep)")
        return

    @settings(max_examples=200, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
    @given(sep=st.floats(2.5, 12.0), up=st.booleans(), grade=st.floats(0.0, 0.25), h=st.floats(0.0, 0.5),
           frac=st.floats(0.1, 0.9), lat=st.floats(0.0, 1.0), on_other=st.booleans())
    def prop(sep, up, grade, h, frac, lat, on_other):
        n, step = 11, 10.0
        own = RoadPoly("own", [(i * step, 0.0) for i in range(n)], 8.0, z=[grade * i * step for i in range(n)])
        dz = sep if up else -sep
        other = RoadPoly("other", [(i * step, 1.5) for i in range(n)], 8.0,
                         z=[grade * i * step + dz for i in range(n)])
        x = frac * (n - 1) * step
        want, z = ("other", grade * x + dz + h) if on_other else ("own", grade * x + h)
        for name, hit in _snaps([own, other], x, lat, 0.0, z):
            assert hit is not None and hit.road_id == want, (name, hit and hit.road_id)

    prop()


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
    print("test_label_deck_assign: OK")


if __name__ == "__main__":
    main()
