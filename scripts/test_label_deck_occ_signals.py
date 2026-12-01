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


# ------------------------------------------------------------------ audit M2 / M3 / G1
# Poses: /workspace/shared-cache/gvd-visual-audit.md (raw/synth_scenes.jsonl, ego on
# a nav road at ride 0.2 m, up = +z) and real clip_000 state rows f0 / f60.

_POLYS = None
_DECK_SCENES = {  # name: (pos, dir)
    "garage_890810": ((-1466.99, -935.76, 100.56), (-0.698, -0.716, 0.0)),
    "garage_890825": ((-1448.36, -956.86, 97.56), (0.735, -0.678, 0.0)),
    "spiral_894606_k60": ((-718.5, 748.35, 91.42), (-0.103, -0.988, -0.113)),
    "spiral_894606_k110": ((-703.06, 738.32, 88.49), (-0.001, 1.0, 0.0)),
    "spiral_894606_k170": ((-706.53, 725.41, 85.49), (0.936, 0.353, 0.0)),
}


def _scene_roads(pos, ego_dir, radius=110.0, up=(0.0, 0.0, 1.0)):
    global _POLYS
    from python.collect.road_dump import load_road_dump

    if _POLYS is None:
        _POLYS = load_road_dump(FIXTURE)[0]
    near = [p for p in _POLYS
            if np.min(np.hypot(np.asarray(p.xy)[:, 0] - pos[0], np.asarray(p.xy)[:, 1] - pos[1])) < radius]
    return near, roads_to_ego(near, list(pos), list(ego_dir), list(up))


def _kept_points(kept, step=0.5):
    """Kept road surface points (ego frame, (M,3)), resampled every ``step`` m, inside the grid."""
    from python.perception.occ_geometry import DEFAULT_GRID as G

    out = []
    for r in kept:
        if r.z is None:
            continue
        for a, b, za, zb in zip(r.xy[:-1], r.xy[1:], r.z[:-1], r.z[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            t = np.linspace(0.0, 1.0, n + 1)[:, None]
            out.append(np.c_[a + t * (b - a), za + t[:, 0] * (zb - za)])
    P = np.vstack(out)
    return P[(np.abs(P[:, 0]) < G.x_max) & (P[:, 1] > G.y_min) & (P[:, 1] < G.y_max)]


def test_audit_m2_ramp_connected_level_not_kept() -> None:
    """M2: the walk climbed the ramp to the garage level 3.0 m under the car (890825, 3.6 m
    away) and the spiral laps over / under it (65-102 stacked pairs). No kept road more
    than DECK_DZ_M off the car's ground within 5 m in plan, no two kept surfaces stacked."""
    from python.debug.gt_geom import DECK_DZ_M, ego_ground_z
    from python.train.occ_map_labels import deck_roads

    g = ego_ground_z(0.0)
    for name, (pos, d) in _DECK_SCENES.items():
        _, mr = _scene_roads(pos, d)
        P = _kept_points(deck_roads(mr))
        plan = np.hypot(P[:, 0], P[:, 1])
        bad = (plan < 5.0) & (np.abs(P[:, 2] - g) > DECK_DZ_M)
        assert not bad.any(), (name, P[bad][:3])
        assert ((plan < 1.0) & (np.abs(P[:, 2] - g) < DECK_DZ_M)).any(), name  # the car's own road stays
        dxy = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        stack = (dxy < 1.5) & (np.abs(P[:, None, 2] - P[None, :, 2]) > DECK_DZ_M)
        assert not stack.any(), (name, int(stack.sum()) // 2, P[np.argwhere(stack)[0]].round(1).tolist())


def test_audit_m3_wide_same_height_road_joins() -> None:
    """M3: 893446 (19 m wide, dz 0.0) ends 4.2 m from the through road's centreline, past
    the fixed 4 m join: dropped, its lot black. Join radius scales by the road's width."""
    from python.train.occ_map_labels import deck_roads

    near, mr = _scene_roads((-189.79, -250.31, 118.98), (-0.863, -0.506, 0.0))
    kept = deck_roads(mr)
    k = [i for i, p in enumerate(near) if p.road_id in ("893446", "893446.0")]
    assert k, "893446 not in the fixture"
    r = mr[k[0]]
    assert r.width_m > 15.0, r.width_m
    assert any(np.min(np.hypot(*(r.xy - q.xy[0]).T)) < 1e-3 or np.min(np.hypot(*(q.xy - r.xy[0]).T)) < 1e-3
               for q in kept if q.z is not None), "893446 dropped"


def test_audit_g1_signal_far_off_deck_dropped() -> None:
    """G1: the grade allowance alone (0.5 m per plan metre) never dropped a light.
    stop 115 on the overpass 8.1 m over the car 30 m ahead (stacked_under 890836_6) and
    clip_000 f0 stop 59 (+20.2 m, 110 m away) are dropped; clip_000 stop 148 seen from
    the 26% hill it stands on (f60, 16.6 m away, 4.4 m off the line) stays."""
    s115 = {"instance": "stop 115", "pos": {"x": -1117.454102, "y": -540.1702271, "z": 104.3589935}, "state": "basicStop"}
    s59 = {"instance": "stop 59", "pos": {"x": -778.0122681, "y": 202.2620239, "z": 138.6791534}, "state": "basicStop"}
    s148 = {"instance": "stop 148", "pos": {"x": -669.1719971, "y": 97.88362122, "z": 116.7414398}, "state": "basicStop"}
    assert labels_from_signals([s115], [-1133.46, -565.18, 96.25], [0.48, 0.877, -0.028]) == []
    assert labels_from_signals([s59], [-723.3416956504807, 105.90657091513276, 118.45723301084217],
                               [0.8191359043121338, 0.573530375957489, -0.008898909203708172]) == []
    assert len(labels_from_signals([s148], [-681.4911595731974, 86.74224096536636, 112.56271925196052],
                                   [0.6825078725814819, -0.6827455163002014, -0.2608477473258972])) == 1


def test_audit_m4_same_level_road_stable_across_ticks() -> None:
    """M4: a same-level road joined to the car's road only through a long path dropped out
    when the walk's path cost passed the budget: clip028 f254 -> f255 (890064 / 890073 /
    890074, dz +0.04..+0.17 m) and clip003 f323 -> f324 (895671 / 895901), 44-49% of the
    drivable cells gone in one tick. Real ego rows (pos, dir, up) of both ticks."""
    from python.train.occ_map_labels import deck_roads

    cases = {
        "clip028_f254": (((-188.70338848233223, 1686.026943743229, 75.12046828866005),
                          (-0.614637553691864, 0.7887462377548218, 0.009993971325457096),
                          (-0.012103810906410217, -0.021869443356990814, 0.9996874928474426)),
                         ((-190.14365473389626, 1687.8702311515808, 75.17858604341745),
                          (-0.6145193576812744, 0.788826048374176, 0.010928461328148842),
                          (-0.012195269577205181, -0.023234998807311058, 0.9996556639671326)),
                         ("890064", "890073", "890074")),
        "clip003_f323": (((978.352456741035, -370.49164593219757, 157.32763068564236),
                          (0.24402840435504913, 0.9677958488464355, -0.0618155412375927),
                          (0.018852783367037773, 0.05915316566824913, 0.9980708360671997)),
                         ((978.8683827221394, -368.1363990306854, 157.21658322773874),
                          (0.22031202912330627, 0.9734805822372437, -0.06162980571389198),
                          (0.018975887447595596, 0.05908290669322014, 0.9980726838111877)),
                         ("895671", "895901")),
    }
    for name, (t0, t1, rids) in cases.items():
        got = []
        for pos, d, up in (t0, t1):
            near, mr = _scene_roads(pos, d, radius=90.0, up=up)
            kept = deck_roads(mr)
            ids = {p.road_id.split(".")[0] for p, r in zip(near, mr)
                   if r.z is not None and any(np.min(np.hypot(*(r.xy - k.xy[0]).T)) < 1e-6 for k in kept if k.z is not None)}
            got.append((ids, build_map_labels(mr).drivable_keys.size))
        for rid in rids:
            assert (rid in got[0][0]) == (rid in got[1][0]), (name, rid, rid in got[0][0], rid in got[1][0])
            assert rid in got[1][0], (name, rid)
        assert got[1][1] >= 0.8 * got[0][1], (name, got[0][1], got[1][1])


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
    print("test_label_deck_occ_signals: OK")


if __name__ == "__main__":
    main()
