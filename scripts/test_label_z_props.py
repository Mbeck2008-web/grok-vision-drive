#!/usr/bin/env python3
"""Label audit bugs 1+2 (2026-11-30): road snap and junction graph across decks. CPU, no BeamNG.

Bug 1: ``gt_geom`` snapped a car in the clip_015 tunnel onto the surface road 10.5 m
overhead (2-D nearest). Bug 2: ``junction_grade.graph_from_network`` merged road ends
and split roads across decks, so a tunnel under an interchange became a junction.

Gate (both): a road point is on another deck when the ROAD'S OWN height at the car's
plan foot point (linear between the segment's node heights) is more than
``gt_geom.DECK_DZ_M`` = 3 m from the car's z. Never "ego z vs a point ahead": the foot
is at the car's station, so along-road grade adds nothing (Skeptic pre-gate).

Invariants (property tests below, hypothesis; dev-only dep):
S1 grade invariance: on a 0-15% road >= 60 m long, nodes up to 50 m apart, any station,
   ego z = road z + 0..1.5 m -> that road is the snap / acquire / follow / label.
S2 stacked rejection: a road >= 3.5 m above or below (same grade), 2-D closer to the
   car, is never returned.
S3 z=None, NaN or inf ego z, and roads without heights all give the old 2-D answer.
S4 no NaN out; empty and degenerate roads -> None, no exception.
S5 one road stacked on itself (garage ramp / spiral): the car's own level is used.
J1 road ends > 3.5 m apart in z never merge or split each other: no junction.
J2 same-level ends within MERGE_M (plan) still make the T, also on a 15% grade.
J3 crossings: a pose >= 3.5 m off every incident road is not inside the junction; a
   pose climbing a 12% ramp through it is.
J4 networks without heights: identical graph to the 2-D build; empty spec -> empty graph.

Counterexamples on main 6264a3f (hypothesis, shrunk), before this change:
  S2: grade=0.0, d=4.0 below, lat=0.0 -> _acquire returned 'other' (the deck 4 m down).
  S5: d=4.0, lat=1.0, x=10.0 -> dist 0.5: the upper leg of the same road, not the lower.
  J1: dz=4.0 below, x0=30.0, y0=1.0 -> junction ['n2'] between decks.
  J3: d=4.0 below, grade=0.0 -> 1 crossing for a pose 4 m under the junction.
Against a first, foot-only gate (road z at the clamped foot only), also shrunk:
  S2: grade=0.125, d=4.0 below, frac=0.5 -> 'other' taken at a clamped segment end
      10 m ahead, where the lower road has climbed to within 3 m. Hence the second
      height (the segment's grade line at the car's station) in gt_geom._off_deck.
  J3: d=4.0 below, grade=0.0625 -> the tunnel pose 16 m past the node matched the flat
      side road's clamped end. Hence: compare with the plan-nearest incident edge only.
After: every check and property holds.

gvd/label-deck-assign (2026-12-01): the 3 m boundary is gone. Measured wcusa
garage / spiral decks are exactly 3.0 m apart, so |ref z - road z| <= 3.0 took
the level above (3.0 - ref height). Now ``python.debug.deck``: surface z = ref z
- 0.2 m, deck = nearest road surface under the car (within 2.0 m), same deck
within 1.5 m of it. check_gate_boundary / check_junction_boundary /
check_both_heights_gate / prop_j2 moved to those values (SAME_DECK_M,
ASSIGN_M, H_REF_M below); every other check and property is unchanged.
"""
from __future__ import annotations

import inspect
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

import junction_grade as jg  # noqa: E402
from python.debug import gt_geom  # noqa: E402
from python.debug.gt_geom import RoadFollow, RoadPoly  # noqa: E402

SPEC_DZ_M = 3.0  # the spec value, not read from gt_geom, so a changed constant fails here
MARGIN_M = 0.5  # stacked decks are generated at >= SPEC_DZ_M + this
# gvd/label-deck-assign (python.debug.deck): measured wcusa garage / spiral decks
# are exactly 3.0 m apart, so the boundary moved. Spec values, not read from the module:
SAME_DECK_M = 1.5  # same deck within this of the car's deck (half the 3.0 m spacing)
ASSIGN_M = 2.0  # a lone road under the car is its deck within this of its surface z
H_REF_M = 0.2  # ref node above the road surface (measured p50 0.11 / 0.24 m)


def _takes_z(fn) -> bool:
    return "z" in inspect.signature(fn).parameters


def _snap(fn, roads, x, y, heading, z, **kw):
    """Call with ``z`` when the function takes one (so the props also run on main)."""
    if _takes_z(fn):
        return fn(roads, x, y, heading, z=z, **kw)
    return fn(roads, x, y, heading, **kw)


def _all_snaps(roads, x, y, heading, z):
    """(name, hit) for every road-snap entry point."""
    out = [
        ("project_road", _snap(gt_geom.project_road, roads, x, y, heading, z)),
        ("_acquire", _snap(gt_geom._acquire, roads, x, y, heading, z)),
        ("project_follow", _snap(gt_geom.project_follow, roads, x, y, heading, z, follow=RoadFollow())),
    ]
    # label_edge caches its grid on id(roads) + len: a fresh list in a freed list's
    # slot reads the old grid (pre-existing; live callers keep one list). Not ours.
    gt_geom._GRID_CACHE.clear()
    label, _mem, _refused = _snap(gt_geom.follow_label, roads, x, y, heading, z, follow=RoadFollow())
    out.append(("follow_label", label))
    return out


def _line(road_id, n, step, grade, z0=0.0, y=0.0, width=8.0, with_z=True):
    xy = [(i * step, y) for i in range(n)]
    z = [z0 + grade * i * step for i in range(n)] if with_z else None
    return RoadPoly(road_id, xy, width, z=z)


def _edges(pts, w=8.0):
    return [{"left": [x, y + w / 2, z], "right": [x, y - w / 2, z], "middle": [x, y, z]} for x, y, z in pts]


def _edges_y(pts, w=8.0):
    """Edge records for a road running along y."""
    return [{"left": [x - w / 2, y, z], "right": [x + w / 2, y, z], "middle": [x, y, z]} for x, y, z in pts]


def _junction_net(dz, x0=100.0, y0=2.0, grade=0.0, side_grade=0.0):
    """Through road along x (grade ``grade``); side road leaving +y from (x0, y0), its end ``dz`` off."""
    base = grade * x0 + dz
    return {
        "low": {"edges": _edges([(float(x), 0.0, grade * x) for x in range(0, 201, 20)]), "drivability": "1"},
        "side": {
            "edges": _edges_y([(x0, y0 + s, base + side_grade * s) for s in range(0, 101, 20)]),
            "drivability": "1",
        },
    }


def _drive_rows(z_of_x, y=0.0):
    return [{"pos": [float(x), y, z_of_x(float(x))], "heading_rad": 0.0} for x in range(0, 201, 2)]


# ------------------------------------------------------------ deterministic fail-first checks


def check_tunnel_snaps_own_deck() -> None:
    """Audit repro: tunnel road z=88, surface road z=98.5 offset 1.5 m; car in the tunnel."""
    tunnel = gt_geom.parse_road_edges("tunnel", _edges([(x, 0.0, 88.0) for x in range(0, 101, 10)]))
    surface = gt_geom.parse_road_edges("surface", _edges([(x, 1.5, 98.5) for x in range(0, 101, 10)]))
    for name, hit in _all_snaps([tunnel, surface], 50.0, 1.4, 0.0, 88.5):
        assert hit is not None, name
        assert hit.road_id == "tunnel", f"{name} snapped to {hit.road_id} 10.5 m above the car"
    # Same car on the surface deck gets the surface road.
    for name, hit in _all_snaps([tunnel, surface], 50.0, 1.4, 0.0, 99.0):
        assert hit is not None and hit.road_id == "surface", (name, hit)


def check_ramp_label_survives() -> None:
    """12% ramp over 100 m with nodes 50 m apart: the label holds at every station.

    Node heights alone are 6 m apart per segment, so a gate on the node height (or the
    ego z vs a point ahead) would drop it mid-segment. A flat road 4 m to the side.
    """
    ramp = _line("ramp", 3, 50.0, 0.12)
    flat = _line("flat", 11, 10.0, 0.0, y=4.0)
    for x in range(0, 101, 2):
        z = 0.12 * x + 0.5
        for name, hit in _all_snaps([ramp, flat], float(x), 0.3, 0.0, z):
            assert hit is not None, (name, x)
            if x >= 30:  # flat road is > 3 m below from here: never the label
                assert hit.road_id == "ramp", (name, x, hit.road_id)
    # The same ramp going down (heading west).
    for x in range(100, -1, -5):
        for name, hit in _all_snaps([ramp], float(x), -0.3, math.pi, 0.12 * x + 1.2):
            assert hit is not None and hit.road_id == "ramp", (name, x)


def check_garage_levels_rejected() -> None:
    """Parking levels ~4 m apart (gt_geom JOIN_DZ_M comment): the other level is not a hit."""
    lower = _line("L0", 6, 10.0, 0.0, z0=0.0)
    upper = _line("L1", 6, 10.0, 0.0, z0=4.0, y=1.0)
    for name, hit in _all_snaps([lower, upper], 25.0, 0.9, 0.0, 0.6):
        assert hit is not None and hit.road_id == "L0", (name, hit)
    assert gt_geom.project_road([upper], 25.0, 0.9, 0.0, z=0.6) is None
    assert gt_geom.project_road([upper], 25.0, 0.9, 0.0) is not None  # no z: 2-D as before


def check_gate_boundary() -> None:
    """Lone road: surface z (ref z - H_REF_M) within ASSIGN_M is its deck, beyond is not (both signs, +-0.01 m).

    Was |ref z - road z| <= 3.0, which took the garage level 3.0 m above (deck-assign).
    """
    road = _line("r", 3, 10.0, 0.0, z0=10.0)
    for dz, ok in ((ASSIGN_M - 0.01, True), (-ASSIGN_M + 0.01, True), (ASSIGN_M + 0.01, False), (-ASSIGN_M - 0.01, False),
                   (3.0, False), (-3.0, False), (0.0, True)):
        hit = gt_geom.project_road([road], 5.0, 0.0, 0.0, z=10.0 + H_REF_M + dz)
        assert (hit is not None) is ok, (dz, hit)


def check_missing_heights_not_gated() -> None:
    """A segment with an end height missing, NaN / inf / bool ego z: plan only."""
    part = RoadPoly("p", [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)], 8.0, z=[0.0, None, 0.0])
    assert gt_geom.project_road([part], 5.0, 0.0, 0.0, z=50.0) is not None
    road = _line("r", 3, 10.0, 0.0)
    ref = gt_geom.project_road([road], 5.0, 1.0, 0.0)
    for bad in (None, float("nan"), float("inf"), -float("inf"), "x", True):
        got = gt_geom.project_road([road], 5.0, 1.0, 0.0, z=bad)
        assert got == ref, bad
    assert gt_geom.pose_z([1.0, 2.0, 3.0]) == 3.0
    assert gt_geom.pose_z([1.0, 2.0]) is None and gt_geom.pose_z(None) is None
    assert gt_geom.pose_z([1.0, 2.0, float("nan")]) is None


def check_degenerate_inputs() -> None:
    assert gt_geom.project_road([], 0.0, 0.0, 0.0, z=0.0) is None
    dot = RoadPoly("d", [(1.0, 1.0), (1.0, 1.0)], 8.0, z=[0.0, 0.0])
    assert gt_geom.project_road([dot], 0.0, 0.0, 0.0, z=0.0) is None
    assert gt_geom.follow_label([], 0.0, 0.0, 0.0, RoadFollow(), z=0.0)[0] is None
    assert not jg.graph_from_network({}).nodes
    assert not jg.graph_from_network(None).edges
    assert not jg.graph_from_network({"x": {"edges": []}}).edges


def check_no_junction_across_decks() -> None:
    """Audit repro: overpass road at z=10 ends right above the middle of a through road."""
    net = {
        "low": {"edges": _edges([(x, 0.0, 0.0) for x in range(0, 201, 20)]), "drivability": "1"},
        "high": {"edges": _edges_y([(100.0, y, 10.0) for y in range(2, 203, 20)]), "drivability": "1"},
    }
    g = jg.graph_from_network(net)
    assert not g.junctions(), f"2-D merge made junction(s) between roads 10 m apart in z: {g.junctions()}"
    assert len(g.edges) == 2, [e.name for e in g.edges]


def check_same_level_t_and_ramp_crossing() -> None:
    """A real T on a 12% grade still forms; driving up through it is one crossing."""
    g = jg.graph_from_network(_junction_net(0.0, grade=0.12, side_grade=0.05))
    assert len(g.junctions()) == 1, g.junctions()
    node = g.junctions()[0]
    assert abs(g.node_z[node] - 0.12 * 100.0) < 0.5, g.node_z
    up = jg.crossings(_drive_rows(lambda x: 0.12 * x + 0.5), g)
    assert len(up) == 1 and up[0]["node"] == node, up
    # The tunnel 6 m under that junction drives through nothing.
    under = jg.crossings(_drive_rows(lambda x: 0.12 * x - 6.0), g)
    assert under == [], under


def check_flat_network_unchanged() -> None:
    """Heights dropped: the graph is the old 2-D one (the overpass is a T again)."""
    net = {
        "low": {"edges": [{"middle": [x, 0.0], "width": 8.0} for x in range(0, 201, 20)]},
        "high": {"edges": [{"middle": [100.0, y], "width": 8.0} for y in range(2, 203, 20)]},
    }
    g = jg.graph_from_network(net)
    assert len(g.junctions()) == 1 and not g.node_z
    assert all(e.z is None for e in g.edges)
    rows = [{"pos": [float(x), 0.0, 40.0], "heading_rad": 0.0} for x in range(0, 201, 2)]
    assert len(jg.crossings(rows, g)) == 1  # no road heights: plan only


def check_junction_boundary() -> None:
    """Ends SAME_DECK_M apart in z are one deck; +0.01 m are two (both signs); 3.0 m never joins.

    A pose is inside when its surface z (ref z - H_REF_M) is within SAME_DECK_M.
    """
    for dz, joined in ((SAME_DECK_M, True), (-SAME_DECK_M, True), (SAME_DECK_M + 0.01, False),
                       (-SAME_DECK_M - 0.01, False), (3.0, False), (-3.0, False)):
        g = jg.graph_from_network(_junction_net(dz))
        assert (len(g.junctions()) == 1) is joined, (dz, g.junctions())
    g = jg.graph_from_network(_junction_net(0.0))
    for dz, inside in ((SAME_DECK_M - 0.01, True), (-SAME_DECK_M + 0.01, True), (SAME_DECK_M + 0.01, False),
                       (-SAME_DECK_M - 0.01, False), (3.0, False), (-3.0, False)):
        got = jg.crossings(_drive_rows(lambda x, dz=dz: H_REF_M + dz), g)
        assert (len(got) == 1) is inside, (dz, got)


def _tunnel_pair():
    tunnel = gt_geom.parse_road_edges("tunnel", _edges([(x, 0.0, 88.0) for x in range(0, 101, 10)]))
    surface = gt_geom.parse_road_edges("surface", _edges([(x, 1.5, 98.5) for x in range(0, 101, 10)]))
    return [tunnel, surface]


def check_gt_logger_uses_car_height() -> None:
    """The drive-log GT (center_x, curve_preview, write) passes the pose z to the snap."""
    import tempfile

    from python.debug.gt_logger import GroundTruthLogger

    class Pose:
        pos = (50.0, 3.5, 88.5)  # on a surface lane center in plan; in the tunnel by height
        dir = (1.0, 0.0, 0.0)
        speed_mps = 8.0
        damage = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for use in ("center_x", "curve_preview", "write"):
            logger = GroundTruthLogger(folder / f"{use}.jsonl", folder / f"frames_{use}")
            logger._roads = _tunnel_pair()
            logger._road_note = ""
            logger._ensure_roads = lambda *a, **k: None  # no BeamNG here
            if use == "center_x":
                ref = gt_geom.project_road(logger._roads, 50.0, 3.5, 0.0, z=88.5)
                want = gt_geom.ego_center_x(ref.lane_offset_m, ref.heading_err_rad, 8.0)
                assert abs(logger.center_x(Pose()) - want) < 1e-9, use
            elif use == "curve_preview":
                assert logger.curve_preview(Pose(), dt_s=0.1).road_id == "tunnel", use
            else:
                row = logger.write(vdata=Pose(), engaged=False, lane_x=None, lane_src="none",
                                   steer=0.0, steer_why="", frame_cmd_ms=0.0)
                assert row["road_id"] == "tunnel", (use, row.get("road_id"))


def check_collector_passes_height() -> None:
    """collect_scene_lanes labels with follow_label(..., z=pose_z(pos)) (the training-label path)."""
    import ast

    tree = ast.parse((ROOT / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "follow_label"]
    assert calls, "follow_label call not found"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "z" in kw, "follow_label called without the car height"
        val = kw["z"]
        assert isinstance(val, ast.Call) and getattr(val.func, "id", "") == "pose_z", ast.dump(val)
        assert isinstance(val.args[0], ast.Name) and val.args[0].id == "pos", ast.dump(val)


def check_both_heights_gate() -> None:
    """``_off_deck`` needs BOTH the clamped-foot height and the grade line at the car.

    Past the tip of a 15% ramp the line reaches the car's height while the road
    itself (its tip) is 4.5 m off: not a hit, either sign.
    """
    for sign in (1.0, -1.0):
        ramp = RoadPoly("ramp", [(0.0, 1.5), (30.0, 1.5)], 8.0, z=[0.0, sign * 4.5])
        assert gt_geom.project_road([ramp], 60.0, 0.0, 0.0, z=sign * 9.0) is None, sign
        assert gt_geom.project_road([ramp], 60.0, 0.0, 0.0) is not None  # 2-D: as before
        own = RoadPoly("own", [(50.0, 0.0), (150.0, 0.0)], 8.0, z=[sign * 9.0, sign * 9.0])
        for name, hit in _all_snaps([ramp, own], 60.0, 0.0, 0.0, sign * 9.0):
            assert hit is not None and hit.road_id == "own", (name, sign, hit)
    seg = RoadPoly("s", [(0.0, 0.0), (10.0, 0.0)], 8.0, z=[0.0, 1.5])
    # (t_raw, t, z, gated): foot 1.5 / line 3.0 at the car's station x=20.
    # ``z`` here is the deck height (gt_geom.deck_z), compared within SAME_DECK_M.
    for t_raw, t, z, gated in ((2.0, 1.0, 3.0, False), (2.0, 1.0, 4.6, True), (2.0, 1.0, -0.1, True),
                               (0.5, 0.5, 0.75 + SAME_DECK_M, False), (0.5, 0.5, 0.75 - SAME_DECK_M - 0.01, True),
                               (0.5, 0.5, 0.75 + 3.0, True)):
        assert gt_geom._off_deck(seg, 0, t_raw, t, z) is gated, (t_raw, z)
    assert gt_geom._off_deck(seg, 0, 0.5, 0.5, None) is False
    assert gt_geom.project_road([_line("hi", 3, 10.0, 0.0, z0=10.0)], 5.0, 0.0, 0.0, z=True) is not None


def _spiral(d=6.0):
    xy = [(float(i), 0.0) for i in range(0, 101, 10)] + [(110.0, 0.75)] + [(float(i), 1.5) for i in range(100, -1, -10)]
    zs = [0.0] * 11 + [d / 2.0] + [d] * 11
    return RoadPoly("spiral", xy, 6.0, z=zs)


def check_locked_follow_stays_on_level() -> None:
    """Locked on a road stacked on itself: project_follow / follow_label keep the car's level."""
    road = _spiral()
    for lat in (0.8, 1.0, 1.3):
        follow = RoadFollow(road_id="spiral", forward_heading=0.0)
        hit = gt_geom.project_follow([road], 50.0, lat, 0.0, follow, z=0.4)
        assert hit is not None and abs(hit.dist_m - lat) < 1e-6, ("project_follow", lat, hit)
        for locked in (True, False):
            gt_geom._GRID_CACHE.clear()
            follow = RoadFollow(road_id="spiral" if locked else "")
            label, _mem, _ref = gt_geom.follow_label([road], 50.0, lat, 0.0, follow, z=0.4)
            assert label is not None and abs(label.dist_m - lat) < 1e-6, ("follow_label", locked, lat, label)


def check_locked_on_other_deck_relabels() -> None:
    """Locked on the surface road, the car is now in the tunnel under it: the tunnel is the label."""
    roads = _tunnel_pair()
    gt_geom._GRID_CACHE.clear()
    follow = RoadFollow(road_id="surface", tangent_heading=0.0)
    label, _mem, _ref = gt_geom.follow_label(roads, 50.0, 1.4, 0.0, follow, z=88.5)
    assert label is not None and label.road_id == "tunnel", label


def check_chord_on_own_level() -> None:
    """The label heading comes from the car's level when the other level crosses 2-D closer."""
    # Lower leg along x at z=0; the upper leg (z=6) crosses over (50, 0.5) at 30 deg.
    ang = math.radians(30.0)
    up = [(50.0 + s * math.cos(ang), 0.5 + s * math.sin(ang)) for s in (-60.0, -30.0, 0.0, 30.0, 60.0)]
    xy = [(0.0, 0.0), (25.0, 0.0), (50.0, 0.0), (75.0, 0.0), (100.0, 0.0), (130.0, 40.0)] + list(reversed(up))
    road = RoadPoly("loop", xy, 7.0, z=[0.0] * 5 + [3.0] + [6.0] * 5)
    gt_geom._GRID_CACHE.clear()
    label, _mem, _ref = gt_geom.follow_label([road], 50.0, 0.5, 0.0, RoadFollow(), z=0.4)
    assert label is not None and abs(label.heading_err_rad) < 0.02, label


def check_successor_on_own_level() -> None:
    """Past the end of the followed road: the continuation on the car's level, not the deck above."""
    a = RoadPoly("a", [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)], 8.0, z=[0.0, 0.0, 0.0])
    b = RoadPoly("b", [(100.0, 0.0), (150.0, 0.0), (200.0, 0.0)], 8.0, z=[0.0, 0.0, 0.0])
    c = RoadPoly("c", [(100.0, 0.5), (150.0, 0.5), (200.0, 0.5)], 8.0, z=[6.0, 6.0, 6.0])
    gt_geom._GRID_CACHE.clear()
    roads = [a, b, c]
    follow = RoadFollow(road_id="a", tangent_heading=0.0)
    label = gt_geom.label_edge(roads, 120.0, 0.4, 0.0, follow, z=0.4)
    assert label is not None and label.road_id == "b", label
    # project_follow: car near the tip of a at speed hands over to the chained road on its level.
    hi = RoadPoly("b2", [(100.0, 0.0), (150.0, 0.0), (160.0, 20.0), (150.0, 40.0), (110.0, 0.3), (50.0, 0.3)],
                  8.0, z=[0.0, 0.0, 3.0, 6.0, 6.0, 6.0])
    follow = RoadFollow(road_id="a", forward_heading=0.0)
    hit = gt_geom.project_follow([a, hi], 97.0, 0.2, 0.0, follow, speed_mps=20.0, z=0.4)
    assert hit is not None and hit.road_id == "b2" and abs(hit.dist_m - math.hypot(3.0, 0.2)) < 1e-6, hit


def check_end_to_end_decks() -> None:
    """Road ends meeting in plan only (one 10 m up) are not one node; same-level ends are."""
    net = {
        "a": {"edges": _edges([(float(x), 0.0, 0.0) for x in range(0, 101, 20)])},
        "b": {"edges": _edges([(float(x), 0.0, 0.0) for x in range(100, 201, 20)])},
        "c": {"edges": _edges_y([(101.0, 1.0 + s, 10.0) for s in range(0, 101, 20)])},
    }
    import itertools

    for order in itertools.permutations(net):  # any dump order
        g = jg.graph_from_network({k: net[k] for k in order})
        assert not g.junctions(), (order, g.junctions())
        ends = {e.name: {e.a, e.b} for e in g.edges}
        assert ends["c"].isdisjoint(ends["a"] | ends["b"]), (order, ends)  # the deck above shares no node
        assert ends["a"] & ends["b"], (order, ends)  # the same-level ends still do
    flat = jg.graph_from_network({**net, "c": {"edges": _edges_y([(101.0, 1.0 + s, 0.4) for s in range(0, 101, 20)])}})
    assert len(flat.junctions()) == 1, flat.junctions()
    # A node first made by a road end without heights takes the next end's height.
    mixed = {
        "a": {"edges": [{"middle": [float(x), 0.0], "width": 8.0} for x in range(0, 101, 20)]},
        "b": {"edges": _edges([(float(x), 0.0, 0.0) for x in range(100, 201, 20)])},
        "c": {"edges": _edges_y([(101.0, 1.0 + s, 10.0) for s in range(0, 101, 20)])},
    }
    g = jg.graph_from_network(mixed)
    assert not g.junctions(), g.junctions()


def check_edge_dz_both_heights() -> None:
    """``_edge_dz`` is the larger of the foot and grade-line offsets (cf. _off_deck)."""
    e = jg.Edge("a", "b", [(0.0, 0.0), (10.0, 0.0)], z=[0.0, 1.5])
    for z, want in ((3.0, 1.5), (4.6, 3.1), (-0.1, 3.1)):
        d, dz = jg._edge_dz(e, 20.0, 0.0, z)
        assert abs(d - 10.0) < 1e-9 and abs(dz - want) < 1e-9, (z, dz)
    assert jg._edge_dz(jg.Edge("a", "b", [(0.0, 0.0), (10.0, 0.0)]), 5.0, 1.0, 0.0) == (1.0, None)


CHECKS = [
    check_tunnel_snaps_own_deck,
    check_ramp_label_survives,
    check_garage_levels_rejected,
    check_gate_boundary,
    check_missing_heights_not_gated,
    check_degenerate_inputs,
    check_no_junction_across_decks,
    check_same_level_t_and_ramp_crossing,
    check_flat_network_unchanged,
    check_junction_boundary,
    check_gt_logger_uses_car_height,
    check_collector_passes_height,
    check_both_heights_gate,
    check_locked_follow_stays_on_level,
    check_locked_on_other_deck_relabels,
    check_chord_on_own_level,
    check_successor_on_own_level,
    check_end_to_end_decks,
    check_edge_dz_both_heights,
]


# ------------------------------------------------------------ properties

PROPS: list = []

if given is not None:
    SET = settings(max_examples=150, deadline=None, derandomize=True,
                   suppress_health_check=[HealthCheck.too_slow])
    grades = st.floats(-0.15, 0.15, allow_nan=False)
    seps = st.floats(SPEC_DZ_M + MARGIN_M, 30.0, allow_nan=False)

    @SET
    @given(grade=grades, step=st.sampled_from([5.0, 10.0, 20.0, 50.0]), frac=st.floats(0.05, 0.95),
           lat=st.floats(-2.5, 2.5), h=st.floats(0.0, 1.5), z0=st.floats(-200.0, 400.0),
           west=st.booleans())
    def prop_s1_grade_invariance(grade, step, frac, lat, h, z0, west):
        n = max(3, int(math.ceil(60.0 / step)) + 1)
        road = _line("same", n, step, grade, z0=z0)
        x = frac * (n - 1) * step
        z = z0 + grade * x + h
        heading = math.pi if west else 0.0
        for name, hit in _all_snaps([road], x, lat, heading, z):
            assert hit is not None and hit.road_id == "same", (name, hit)

    @SET
    @given(grade=grades, d=seps, up=st.booleans(), lat=st.floats(0.0, 1.4), h=st.floats(0.0, MARGIN_M),
           frac=st.floats(0.1, 0.9))
    def prop_s2_stacked_rejection(grade, d, up, lat, h, frac):
        sep = d if up else -d
        own = _line("own", 11, 10.0, grade)
        other = _line("other", 11, 10.0, grade, z0=sep, y=1.5)
        x = frac * 100.0
        z = grade * x + h
        for name, hit in _all_snaps([own, other], x, lat, 0.0, z):
            assert hit is None or hit.road_id != "other", (name, hit.road_id)
        # Only the other deck in the list: no hit at all, never a wrong one.
        hit = _snap(gt_geom.project_road, [other], x, lat, 0.0, z)
        assert hit is None, hit.road_id

    @SET
    @given(grade=grades, lat=st.floats(-3.0, 3.0), x=st.floats(-20.0, 120.0), z=st.floats(-1e3, 1e3),
           bad=st.sampled_from([None, float("nan"), float("inf")]))
    def prop_s3_back_compat(grade, lat, x, z, bad):
        road = _line("r", 11, 10.0, grade, z0=5.0)
        flat = _line("r", 11, 10.0, grade, z0=5.0, with_z=False)
        ref = gt_geom.project_road([road], x, lat, 0.0)
        assert gt_geom.project_road([road], x, lat, 0.0, z=bad) == ref
        assert gt_geom.project_road([flat], x, lat, 0.0, z=z) == gt_geom.project_road([flat], x, lat, 0.0)

    @SET
    @given(pts=st.lists(st.tuples(st.floats(-50, 50), st.floats(-50, 50),
                                  st.one_of(st.none(), st.floats(-20, 20), st.just(float("nan")))),
                        min_size=0, max_size=6),
           x=st.floats(-60, 60), y=st.floats(-60, 60), z=st.one_of(st.none(), st.floats(-30, 30)))
    def prop_s4_no_nan(pts, x, y, z):
        roads = []
        if len(pts) >= 2:
            roads.append(RoadPoly("r", [(p[0], p[1]) for p in pts], 7.0, z=[p[2] for p in pts]))
        hit = gt_geom.project_road(roads, x, y, 0.3, z=z)
        if hit is not None:
            for v in (hit.offset_m, hit.dist_m, hit.lane_offset_m, hit.curvature, hit.heading_err_rad):
                assert math.isfinite(v), hit
        gt_geom.follow_label(roads, x, y, 0.3, RoadFollow(), z=z)
        gt_geom.project_follow(roads, x, y, 0.3, RoadFollow(), z=z)

    @SET
    @given(d=seps, lat=st.floats(0.75, 1.45), x=st.floats(10.0, 90.0))
    def prop_s5_self_stacked(d, lat, x):
        # One polyline out along y=0 at z=0, a hairpin, back along y=1.5 at z=d.
        xy = [(float(i), 0.0) for i in range(0, 101, 10)] + [(110.0, 0.75)] + [(float(i), 1.5) for i in range(100, -1, -10)]
        zs = [0.0] * 11 + [d / 2.0] + [d] * 11
        road = RoadPoly("spiral", xy, 6.0, z=zs)
        hit = _snap(gt_geom.project_road, [road], x, lat, 0.0, 0.25)  # car 0.25 m over the lower leg
        assert hit is not None and abs(hit.dist_m - lat) < 1e-6, (hit.dist_m, lat)

    @SET
    @given(dz=seps, up=st.booleans(), x0=st.floats(30.0, 170.0), y0=st.floats(0.5, 3.5),
           grade=grades, side_grade=grades)
    def prop_j1_levels_never_merge(dz, up, x0, y0, grade, side_grade):
        g = jg.graph_from_network(_junction_net(dz if up else -dz, x0, y0, grade, side_grade))
        assert not g.junctions(), g.junctions()
        ends = {(e.a, e.b) for e in g.edges}
        assert len(g.edges) == 2 and len({n for pair in ends for n in pair}) == 4, ends

    @SET
    @given(dz=st.floats(-SAME_DECK_M + MARGIN_M, SAME_DECK_M - MARGIN_M),
           x0=st.floats(30.0, 170.0), y0=st.floats(0.0, 3.5), grade=grades, side_grade=grades)
    def prop_j2_same_level_still_merges(dz, x0, y0, grade, side_grade):
        g = jg.graph_from_network(_junction_net(dz, x0, y0, grade, side_grade))
        assert len(g.junctions()) == 1, (g.junctions(), [e.name for e in g.edges])

    @SET
    @given(d=seps, up=st.booleans(), grade=st.floats(-0.12, 0.12), h=st.floats(0.0, 1.5))
    def prop_j3_crossings_by_deck(d, up, grade, h):
        g = jg.graph_from_network(_junction_net(0.0, grade=grade))
        on = jg.crossings(_drive_rows(lambda x: grade * x + h), g)
        assert len(on) == 1, on
        off = jg.crossings(_drive_rows(lambda x: grade * x + (d if up else -d)), g)
        assert off == [], off

    PROPS = [prop_s1_grade_invariance, prop_s2_stacked_rejection, prop_s3_back_compat, prop_s4_no_nan,
             prop_s5_self_stacked, prop_j1_levels_never_merge, prop_j2_same_level_still_merges,
             prop_j3_crossings_by_deck]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_label_z_props: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
