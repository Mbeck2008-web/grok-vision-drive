#!/usr/bin/env python3
"""Occupancy ground and signal labels on the ego's deck (labels only, CPU, no BeamNG).

On top of #291 (gvd/label-z-gate 3b1ca3f: ``gt_geom.ego_ground_z`` = z - 0.25,
``gt_geom.same_deck`` = |dz| < 1.5). Before this file's change,
``occ_map_labels.build_map_labels`` painted every road in the grid drivable
whatever its height, and ``signal_labels.labels_from_signals`` dropped the
signal z: the garage level 3.0 m up (wcusa 890810 over 890825), the next
spiral lap (894606) and the road 10.5 m over the clip015 tunnel (895357 over
892726) all became the ego's drivable ground / its traffic light. Measured
geometry: gvd-research-data-labels.md section 1. Every test fails on 3b1ca3f.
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

from python.collect.signal_labels import labels_from_signals  # noqa: E402
from python.debug.gt_geom import RoadPoly, parse_road_edges  # noqa: E402
from python.train.occ_map_labels import MapRoad, build_map_labels, roads_to_ego  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
H_MEASURED = (0.0, 0.11, 0.24, 0.42)  # ref node above the nav surface: 0, p50 x2, p95 max
SPACINGS = (2.5, 2.9, 3.0, 3.1)
_NET: dict | None = None


def _road(rid: str) -> RoadPoly:
    global _NET
    if _NET is None:
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
            _NET = json.load(fh)["road_network"]
    road = parse_road_edges(rid, _NET[rid]["edges"])
    assert road is not None and road.z is not None, rid
    return road


def _crossing(ra: RoadPoly, rb: RoadPoly, near_xy, min_gap: int = 0):
    """Plan crossing of a segment of ``ra`` and one of ``rb`` nearest ``near_xy``: (xy, (i, z, unit), (j, z, unit))."""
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


def _light(x, y, z, state="red"):
    return {"instance": "trafficLight 1", "pos": {"x": float(x), "y": float(y), "z": z}, "state": state}


def _ego_case(low: RoadPoly, high: RoadPoly, near, min_gap=0):
    xy, a, b = _crossing(low, high, near, min_gap)
    lo, hi = (a, b) if a[1] < b[1] else (b, a)
    assert abs((hi[1] - lo[1]) - 3.0) < 0.05, (lo[1], hi[1])  # the measured spacing
    return xy, lo, hi


# ------------------------------------------------------------------ occupancy


def test_occ_garage_890825_upper_level_adds_no_drivable_cell() -> None:
    low, high = _road("890825.0"), _road("890810.0")
    xy, lo, hi = _ego_case(low, high, (-1468.95, -937.88))
    ego_dir = [float(lo[2][0]), float(lo[2][1]), 0.0]
    for h in H_MEASURED:
        ego = [float(xy[0]), float(xy[1]), float(lo[1] + h)]
        both = build_map_labels(roads_to_ego([low, high], ego, ego_dir))
        own = build_map_labels(roads_to_ego([low], ego, ego_dir))
        assert np.array_equal(both.drivable_keys, own.drivable_keys), (h, both.drivable_keys.size, own.drivable_keys.size)
        # On the upper level it is the other way round.
        ego_up = [float(xy[0]), float(xy[1]), float(hi[1] + h)]
        both = build_map_labels(roads_to_ego([low, high], ego_up, ego_dir))
        top = build_map_labels(roads_to_ego([high], ego_up, ego_dir))
        assert np.array_equal(both.drivable_keys, top.drivable_keys), h


def test_occ_spiral_894606_lap_above_not_ground() -> None:
    from python.train.occ_map_labels import deck_roads

    spiral = _road("894606.0")
    xy, lo, hi = _ego_case(spiral, spiral, (-703.08, 734.47), min_gap=40)
    ego_dir = [float(lo[2][0]), float(lo[2][1]), 0.0]
    for h in H_MEASURED:
        ego = [float(xy[0]), float(xy[1]), float(lo[1] + h)]
        kept = deck_roads(roads_to_ego([spiral], ego, ego_dir))
        pts = np.vstack([np.c_[r.xy, r.z] for r in kept])
        near = np.hypot(pts[:, 0], pts[:, 1]) < 8.0
        # ego frame: the lap above is ~3.0 - h over the car's ref node
        assert not (near & (pts[:, 2] > 1.5)).any(), (h, pts[near & (pts[:, 2] > 1.5)][:3])
        assert (near & (np.abs(pts[:, 2] + h) < 0.5)).any(), h  # the car's own lap is kept


def test_occ_synthetic_stacks_no_drivable_cells_from_another_deck() -> None:
    for s in SPACINGS:
        for h in (0.0, 0.24, 0.42):
            own = MapRoad(np.array([[0.0, -20.0], [0.0, 80.0]]), 6.0, np.array([-h, -h]))
            ys = np.arange(-25.0, 25.01, 2.0)  # crossing over ours at y = 20, nodes every 2 m
            cross = MapRoad(np.stack([ys, np.full_like(ys, 20.0)], 1), 6.0, np.full(len(ys), s - h))
            beside = MapRoad(np.array([[12.0, -20.0], [12.0, 80.0]]), 6.0, np.array([s - h, s - h]))
            under = MapRoad(np.array([[-12.0, -20.0], [-12.0, 80.0]]), 6.0, np.array([-s - h, -s - h]))
            alone = build_map_labels([own])
            got = build_map_labels([own, cross, beside, under])
            assert np.array_equal(got.drivable_keys, alone.drivable_keys), (s, h)
            # the same roads on the car's deck do add cells
            cross0 = MapRoad(cross.xy, 6.0, np.full(len(ys), -h))
            assert np.setdiff1d(build_map_labels([own, cross0]).drivable_keys, alone.drivable_keys).size > 0
    # a 20% ramp climbing from the car's road stays drivable to the grid edge
    ramp = MapRoad(np.array([[0.0, -12.0], [0.0, 0.0], [0.0, 50.0]]), 6.0, np.array([-0.24, -0.24, 10.0 - 0.24]))
    assert np.array_equal(build_map_labels([ramp]).drivable_keys,
                          build_map_labels([MapRoad(ramp.xy, 6.0, None)]).drivable_keys)


# ------------------------------------------------------------------ signals


def test_signal_above_clip015_tunnel_not_assigned() -> None:
    tunnel, surface = _road("892726.0"), _road("895357.0")
    xy, a, b = _crossing(tunnel, surface, (-473.81, -242.65))
    low, high = (a, b) if a[1] < b[1] else (b, a)
    assert high[1] - low[1] > 9.0, (low[1], high[1])
    ego_dir = [float(low[2][0]), float(low[2][1]), 0.0]
    for h in H_MEASURED:
        ego = [float(xy[0]), float(xy[1]), float(low[1] + h)]
        for ahead in (0.0, 10.0, 20.0):
            p = xy + ahead * low[2]
            assert labels_from_signals([_light(p[0], p[1], float(high[1]))], ego, ego_dir) == [], (h, ahead)
            got = labels_from_signals([_light(p[0], p[1], float(low[1]))], ego, ego_dir)
            assert len(got) == 1 and got[0]["cls"] == "traffic_light", (h, ahead, got)


def test_signal_garage_and_spiral_level_above_not_assigned() -> None:
    for low, high, near, gap in ((_road("890825.0"), _road("890810.0"), (-1468.95, -937.88), 0),
                                 (_road("894606.0"), _road("894606.0"), (-703.08, 734.47), 40)):
        xy, lo, hi = _ego_case(low, high, near, gap)
        ego_dir = [float(lo[2][0]), float(lo[2][1]), 0.0]
        for h in H_MEASURED:
            ego = [float(xy[0]), float(xy[1]), float(lo[1] + h)]
            p = xy + 2.0 * lo[2]
            assert labels_from_signals([_light(p[0], p[1], float(hi[1]))], ego, ego_dir) == [], (low.road_id, h)
            assert len(labels_from_signals([_light(p[0], p[1], float(lo[1]))], ego, ego_dir)) == 1, (low.road_id, h)


def test_signal_synthetic_stacks() -> None:
    for s in SPACINGS:
        for h in (0.0, 0.24, 0.42):
            for d in (0.0, 2.0, 4.0):
                ego = [0.0, 0.0, h]
                for z in (s, -s):
                    assert labels_from_signals([_light(1.0, d, z)], ego, [0.0, 1.0, 0.0]) == [], (s, h, d, z)
                assert len(labels_from_signals([_light(1.0, d, 0.0)], ego, [0.0, 1.0, 0.0])) == 1
    # on the car's own grade: 30 m up a 20% ramp (6 m), and 46 m back up a 30% hill (clip_000 stop 148)
    assert len(labels_from_signals([_light(0.0, 30.0, 6.0)], [0.0, 0.0, 0.25], [0.0, 0.98, 0.196])) == 1
    assert len(labels_from_signals([_light(5.0, -46.0, 13.7)], [0.0, 0.0, 0.25], [0.0, 0.97, -0.26])) == 1


# ------------------------------------------------------------------ 2-D fallback


def test_missing_z_falls_back_to_2d() -> None:
    for bad in (None, float("nan"), float("inf")):
        assert len(labels_from_signals([_light(0.0, 2.0, 50.0)], [0.0, 0.0, bad], [0.0, 1.0, 0.0])) == 1, bad
        assert len(labels_from_signals([_light(0.0, 2.0, bad)], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])) == 1, bad
    nz = {"instance": "stop 1", "pos": {"x": 0.0, "y": 2.0}, "state": "basicStop"}
    assert len(labels_from_signals([nz], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])) == 1
    assert len(labels_from_signals([_light(0.0, 2.0, 50.0)], [0.0, 0.0], [0.0, 1.0])) == 1
    own = MapRoad(np.array([[0.0, -20.0], [0.0, 80.0]]), 6.0, None)
    other = MapRoad(np.array([[12.0, -20.0], [12.0, 80.0]]), 6.0, None)
    both = build_map_labels([own, other]).drivable_keys
    assert np.setdiff1d(both, build_map_labels([own]).drivable_keys).size > 0  # no z: 2-D, kept


def _finite_roads(roads) -> bool:
    return all(np.isfinite(r.xy).all() and (r.z is None or np.isfinite(r.z).all()) for r in roads)


def test_roads_to_ego_nonfinite_ego_pose() -> None:
    """NaN / inf ego z: the missing-z path (plan only, z None). NaN / inf ego x or y: no roads. Never a NaN point.

    Since b73f170 (#236/#237) a NaN ego z went into ``nan_to_num(z, nan=ego z)``
    and ``world_to_ego``: every ego-frame x, y and z was NaN and
    ``map_edges`` raised ``ValueError: arange: cannot compute length``.
    """
    own = RoadPoly("o", [(0.0, -20.0), (0.0, 80.0)], 6.0, z=[5.0, 5.0])
    side = RoadPoly("s", [(12.0, -20.0), (12.0, 80.0)], 6.0, z=[8.0, 8.0])
    flat_own = RoadPoly("o", [(0.0, -20.0), (0.0, 80.0)], 6.0)
    flat_side = RoadPoly("s", [(12.0, -20.0), (12.0, 80.0)], 6.0)
    ego_dir = [0.0, 1.0, 0.0]
    for up in (None, [0.0, 0.0, 1.0], [0.0, -0.196, 0.98]):
        want = roads_to_ego([flat_own, flat_side], [0.0, 0.0, 5.25], ego_dir, up)  # the missing-z path
        for bad in (float("nan"), float("inf"), -float("inf")):
            got = roads_to_ego([own, side], [0.0, 0.0, bad], ego_dir, up)
            assert _finite_roads(got), (bad, up)
            assert len(got) == len(want) and all(g.z is None for g in got), (bad, up)
            for g, w in zip(got, want):
                assert np.allclose(g.xy, w.xy), (bad, up, g.xy, w.xy)
            labels = build_map_labels(got)  # raised ValueError before
            assert np.array_equal(labels.drivable_keys, build_map_labels(want).drivable_keys), (bad, up)
            for pos in ([bad, 0.0, 5.0], [0.0, bad, 5.0], [bad, bad, bad]):
                assert roads_to_ego([own, side], pos, ego_dir, up) == [], (pos, up)


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
    print("test_label_deck_occ_signals: OK")


if __name__ == "__main__":
    main()
