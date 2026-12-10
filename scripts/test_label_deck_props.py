#!/usr/bin/env python3
"""Deck assignment at real garage / spiral spacings (#291 rework). CPU, no BeamNG.

#291 @ fdf8a20 gated a road as "another deck" when ``abs(road_z - ego_z) > 3.0``.
Measured on west_coast_usa (Historian, gvd-research-data-labels.md section 1):
spiral 894606 laps are 3.000 m apart (20% max grade), garage 890825 / 890810
levels 3.00 m apart, and the ego ref node rides 0.11-0.24 m (p50) / 0.32-0.42 m
(p95) above the nav surface. From the lower level the level above reads
3.0 - h < 3.0 and was taken as the ego's own road (upward-only leak).

Gate under test (gt_geom._off_deck / junction_grade): the ego's GROUND height is
``ego_z - EGO_RIDE_M`` (0.25 m), and a road is the same deck only when its own
height at the ego's plan foot is strictly within ``DECK_DZ_M`` = 1.5 m of that
ground (half the 3.0 m minimum measured spacing). Road vs road (junction ends,
splits): strictly within 1.5 m.

Properties (hypothesis):
D1 stacked decks 2.5-12 m apart, any grade in +-20%, ride h 0-0.45 m, the other deck
   2-D closer: every snap entry point returns the ego's own deck; with only the
   other deck present, no hit at all.
D2 spiral, laps exactly 3.000 m apart, ego lap at 20% grade, node spacing ~1 m,
   neighbour lap 2-D closer (above or below): the ego's own lap.
D3 steep ramps with crest and sag (15-20% grade, smooth vertical curves, coarse
   nodes 2-20 m, ride 0.11-0.42 m): every snap keeps the road, and a follow_label
   drive over the whole profile never loses it.
D4 overpass / underpass 3.5-30 m, crossing at an angle: the ego's own deck.
D5 junctions: road ends 2.5-12 m apart in z never merge; a pose on a deck 2.5-12 m
   above / below a junction (ride h) is never inside it, on the junction's deck it is.
D6 no NaN out, and every call is idempotent (same inputs -> same answer).
Real geometry (tests/fixtures/roads/west_coast_usa.json.gz): spiral 894606 and
garage 890825 under 890810.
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

import junction_grade as jg  # noqa: E402
from python.debug import gt_geom  # noqa: E402
from python.debug.gt_geom import RoadFollow, RoadPoly  # noqa: E402

# Spec values, written out (not read from gt_geom) so a changed constant fails here.
SPEC_DECK_M = 1.5  # same deck: |road z - ego ground z| < this
SPEC_RIDE_M = 0.25  # ego ref node above the nav surface (measured p50 0.11-0.24, p95 0.32-0.42)
RIDES = (0.0, 0.11, 0.24, 0.42)  # 0 and the measured p50 / p95 values
SPACINGS = (2.5, 2.9, 3.0, 3.1)
WCUSA = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"


def _all_snaps(roads, x, y, heading, z):
    """(name, hit) for every road-snap entry point."""
    out = [
        ("project_road", gt_geom.project_road(roads, x, y, heading, z=z)),
        ("_acquire", gt_geom._acquire(roads, x, y, heading, z=z)),
        ("project_follow", gt_geom.project_follow(roads, x, y, heading, RoadFollow(), z=z)),
    ]
    gt_geom._GRID_CACHE.clear()  # label_edge caches its grid on id(roads)
    label, _mem, _refused = gt_geom.follow_label(roads, x, y, heading, RoadFollow(), z=z)
    out.append(("follow_label", label))
    return out


def _line(road_id, n, step, grade, z0=0.0, y=0.0, width=8.0):
    return RoadPoly(road_id, [(i * step, y) for i in range(n)], width,
                    z=[z0 + grade * i * step for i in range(n)])


def _edges(pts, w=8.0):
    return [{"left": [x, y + w / 2, z], "right": [x, y - w / 2, z], "middle": [x, y, z]} for x, y, z in pts]


def _edges_y(pts, w=8.0):
    return [{"left": [x - w / 2, y, z], "right": [x + w / 2, y, z], "middle": [x, y, z]} for x, y, z in pts]


def _junction_net(dz, x0=100.0, y0=2.0, grade=0.0, side_grade=0.0):
    base = grade * x0 + dz
    return {
        "low": {"edges": _edges([(float(x), 0.0, grade * x) for x in range(0, 201, 20)]), "drivability": "1"},
        "side": {"edges": _edges_y([(x0, y0 + s, base + side_grade * s) for s in range(0, 101, 20)]),
                 "drivability": "1"},
    }


def _drive_rows(z_of_x, y=0.0):
    return [{"pos": [float(x), y, z_of_x(float(x))], "heading_rad": 0.0} for x in range(0, 201, 2)]


def _helix(r0=1.4, dr=1.0, laps=4, pitch=3.0, step=1.0):
    """One road climbing ``pitch`` per turn (laps exactly ``pitch`` apart), radius + ``dr`` per lap."""
    xy, zs = [], []
    theta = 0.0
    while theta <= laps * 2.0 * math.pi + 1e-9:
        r = r0 + dr * theta / (2.0 * math.pi)
        xy.append((r * math.cos(theta), r * math.sin(theta)))
        zs.append(pitch * theta / (2.0 * math.pi))
        theta += step / max(r, 0.5)
    return RoadPoly("helix", xy, 4.0, z=zs)


def _profile(g, s1=40.0, curve=30.0, hold=40.0, crest=True):
    """Smooth z(x): flat, vertical curve up to grade g, hold, then over a crest to -g (or a sag back to 0)."""
    end_up = s1 + curve
    end_hold = end_up + hold
    g2 = -g if crest else 0.0
    curve2 = curve if crest else curve / 2.0
    z_up = g * curve / 2.0
    z_hold = z_up + g * hold

    def z(x):
        if x <= s1:
            return 0.0
        if x <= end_up:
            u = x - s1
            return g * u * u / (2.0 * curve)
        if x <= end_hold:
            return z_up + g * (x - end_up)
        u = min(x - end_hold, curve2)
        out = z_hold + g * u + (g2 - g) * u * u / (2.0 * curve2)
        if x > end_hold + curve2:
            out += g2 * (x - end_hold - curve2)
        return out

    return z, end_hold + curve2 + 40.0


def _road_from(z_of_x, length, step, road_id="ramp", width=8.0):
    n = int(math.ceil(length / step)) + 1
    xs = [min(i * step, length) for i in range(n)]
    return RoadPoly(road_id, [(x, 0.0) for x in xs], width, z=[z_of_x(x) for x in xs])


def _load_wcusa(*ids):
    if not WCUSA.exists():
        return None
    net = json.load(gzip.open(WCUSA))["road_network"]
    out = {}
    for rid in ids:
        rec = net.get(f"{rid}.0") or net.get(rid)
        out[rid] = gt_geom.parse_road_edges(rid, rec["edges"])
    return out


def _nearest_foot(road, x, y, want_z, band=1.0):
    """(plan dist, foot z, segment heading) on ``road``, over segments whose foot z is within ``band`` of ``want_z``."""
    best = None
    for i in range(len(road.xy) - 1):
        (ax, ay), (bx, by) = road.xy[i], road.xy[i + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            continue
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        zf = road.z[i] + t * (road.z[i + 1] - road.z[i])
        if abs(zf - want_z) > band:
            continue
        d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if best is None or d < best[0]:
            best = (d, zf, math.atan2(dy, dx))
    return best


# ------------------------------------------------------------ deterministic fail-first checks


def check_spec_constants() -> None:
    assert gt_geom.DECK_DZ_M == SPEC_DECK_M, gt_geom.DECK_DZ_M
    assert getattr(gt_geom, "EGO_RIDE_M", None) == SPEC_RIDE_M, getattr(gt_geom, "EGO_RIDE_M", None)


def check_stacked_decks_measured_spacings() -> None:
    """Decks 2.5 / 2.9 / 3.0 / 3.1 m apart, ride 0-0.42 m, the other deck 2-D closer: own deck, both ways."""
    for d in SPACINGS:
        lower = _line("lower", 11, 10.0, 0.0)
        upper = _line("upper", 11, 10.0, 0.0, z0=d, y=1.5)
        for h in RIDES:
            for name, hit in _all_snaps([lower, upper], 45.0, 1.0, 0.0, h):  # 0.5 m to upper, 1.0 to lower
                assert hit is not None and hit.road_id == "lower", ("ego on lower", d, h, name, hit and hit.road_id)
            for name, hit in _all_snaps([lower, upper], 45.0, 0.5, 0.0, d + h):  # 0.5 to lower, 1.0 to upper
                assert hit is not None and hit.road_id == "upper", ("ego on upper", d, h, name, hit and hit.road_id)
            assert gt_geom.project_road([upper], 45.0, 1.0, 0.0, z=h) is None, ("upper alone", d, h)
            assert gt_geom.project_road([lower], 45.0, 0.5, 0.0, z=d + h) is None, ("lower alone", d, h)


def check_gate_boundary_ground_referenced() -> None:
    """Same deck iff |road z - (ego z - 0.25)| < 1.5 (strict), both signs."""
    road = _line("r", 3, 10.0, 0.0, z0=10.0)
    ground = 10.0 + SPEC_RIDE_M
    for dz, ok in ((0.0, True), (1.49, True), (-1.49, True), (1.5, False), (-1.5, False),
                   (1.51, False), (-1.51, False), (2.75, False), (-3.0, False)):
        hit = gt_geom.project_road([road], 5.0, 0.0, 0.0, z=ground + dz)
        assert (hit is not None) is ok, (dz, hit)


def check_spiral_helix_3m_20pct() -> None:
    """Laps exactly 3.000 m apart, ego lap at ~20% grade (r 2.4 m), neighbour lap 2-D closer above / below."""
    road = _helix()
    for theta_deg in range(0, 360, 15):
        th = 2.0 * math.pi + math.radians(theta_deg)  # lap 1: r = 2.4 m, grade 3 / (2 pi 2.4) = 19.9%
        r = 1.4 + th / (2.0 * math.pi)
        ground = 3.0 * th / (2.0 * math.pi)
        for s in (0.65, 0.8, -0.65, -0.8):  # toward lap 2 (3 m up) or lap 0 (3 m down)
            x, y = (r + s) * math.cos(th), (r + s) * math.sin(th)
            for h in RIDES:
                want = _nearest_foot(road, x, y, ground)
                hit = gt_geom.project_road([road], x, y, th + math.pi / 2.0, z=ground + h)
                assert hit is not None and abs(hit.dist_m - want[0]) < 1e-6, (theta_deg, s, h, hit and hit.dist_m, want)


def check_spiral_894606_upper_lap_rejected() -> None:
    """Real spiral (wcusa 894606): around the measured 85.29 / 88.29 m crossings, the ego's lap, never the one above."""
    roads = _load_wcusa("894606")
    if roads is None:
        skip_check("spiral_894606", "west_coast_usa road fixture missing")
        return
    road = roads["894606"]
    worst = []
    for cx, cy, zlo in ((-703.08, 734.47, 85.29), (-703.1, 733.16, 85.29), (-716.56, 725.38, 85.29)):
        for ox in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for oy in (-1.0, -0.5, 0.0, 0.5, 1.0):
                x, y = cx + ox, cy + oy
                own = _nearest_foot(road, x, y, zlo, band=1.0)
                if own is None or own[0] > 1.5:
                    continue
                for h in RIDES:
                    hit = gt_geom.project_road([road], x, y, None, z=own[1] + h)
                    if hit is None or abs(hit.dist_m - own[0]) > 1e-6:
                        worst.append((x, y, h, own, hit and hit.dist_m))
    assert not worst, f"{len(worst)} poses on the lower lap snapped elsewhere, e.g. {worst[:3]}"


def check_garage_890825_vs_890810() -> None:
    """Real garage levels 3.00 m apart (wcusa): ego on 890825 (97.36 + h) never takes 890810 (100.36)."""
    roads = _load_wcusa("890825", "890810")
    if roads is None:
        skip_check("garage_890825", "west_coast_usa road fixture missing")
        return
    lo, hi = roads["890825"], roads["890810"]
    cx, cy = -1468.95, -937.88
    bad, checked = [], 0
    for ox in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        for oy in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
            x, y = cx + ox, cy + oy
            own = _nearest_foot(lo, x, y, 97.36, band=1.0)
            if own is None or own[0] > lo.width_m / 2.0:
                continue
            for h in RIDES:
                checked += 1
                for name, hit in _all_snaps([lo, hi], x, y, own[2], own[1] + h):
                    if hit is None or hit.road_id != "890825":
                        bad.append((name, x, y, h, hit and hit.road_id))
                if gt_geom.project_road([hi], x, y, own[2], z=own[1] + h) is not None:
                    bad.append(("890810 alone", x, y, h))
    assert checked > 20, checked
    assert not bad, f"{len(bad)} wrong-deck snaps, e.g. {bad[:3]}"


def check_junction_measured_spacings() -> None:
    """Road ends 2.5-3.1 m apart never merge; a pose one deck above / below a junction is not inside it."""
    for d in SPACINGS:
        for sign in (1.0, -1.0):
            g = jg.graph_from_network(_junction_net(sign * d))
            assert not g.junctions(), (d, sign, g.junctions())
    g = jg.graph_from_network(_junction_net(0.0))
    for h in RIDES:
        assert len(jg.crossings(_drive_rows(lambda x, h=h: h), g)) == 1, h
        for d in SPACINGS:
            for sign in (1.0, -1.0):
                got = jg.crossings(_drive_rows(lambda x, h=h, d=d, sign=sign: sign * d + h), g)
                assert got == [], (d, sign, h, got)


def check_junction_boundary() -> None:
    """Junction ends: same deck iff |dz| < 1.5 (strict). Poses: ground = z - 0.25."""
    for dz, joined in ((1.49, True), (-1.49, True), (1.5, False), (-1.5, False)):
        g = jg.graph_from_network(_junction_net(dz))
        assert (len(g.junctions()) == 1) is joined, (dz, g.junctions())
    g = jg.graph_from_network(_junction_net(0.0))
    for dz, inside in ((1.49, True), (-1.49, True), (1.5, False), (-1.5, False)):
        got = jg.crossings(_drive_rows(lambda x, dz=dz: SPEC_RIDE_M + dz), g)
        assert (len(got) == 1) is inside, (dz, got)


def check_crest_sag_20pct_drive() -> None:
    """20% ramp over a crest and into a sag, nodes 20 m apart: follow_label holds the whole drive."""
    for crest in (True, False):
        z_of, length = _profile(0.20, crest=crest)
        road = _road_from(z_of, length, 20.0)
        follow = RoadFollow()
        gt_geom._GRID_CACHE.clear()
        x = 0.0
        while x <= length:
            label, _mem, _ref = gt_geom.follow_label([road], x, 0.8, 0.0, follow, z=z_of(x) + 0.42)
            assert label is not None and label.road_id == "ramp", (crest, x)
            x += 1.0


CHECKS = [
    check_spec_constants,
    check_stacked_decks_measured_spacings,
    check_gate_boundary_ground_referenced,
    check_spiral_helix_3m_20pct,
    check_spiral_894606_upper_lap_rejected,
    check_garage_890825_vs_890810,
    check_junction_measured_spacings,
    check_junction_boundary,
    check_crest_sag_20pct_drive,
]


# ------------------------------------------------------------ properties

PROPS: list = []

if given is not None:
    SET = settings(max_examples=200, deadline=None, derandomize=True,
                   suppress_health_check=[HealthCheck.too_slow])
    rides = st.floats(0.0, 0.45)
    seps = st.floats(2.5, 12.0)

    @SET
    @given(d=seps, grade=st.floats(-0.20, 0.20), h=rides, up=st.booleans(), frac=st.floats(0.1, 0.9),
           closer=st.floats(0.05, 0.7))
    def prop_d1_stacked_own_deck(d, grade, h, up, frac, closer):
        own = _line("own", 11, 10.0, grade)
        other = _line("other", 11, 10.0, grade, z0=d if up else -d, y=1.5)
        x = frac * 100.0
        lat = 0.75 + closer  # other deck is 2-D closer (1.5 - lat < lat)
        z = grade * x + h
        for name, hit in _all_snaps([own, other], x, lat, 0.0, z):
            assert hit is not None and hit.road_id == "own", (name, hit and hit.road_id)
        assert gt_geom.project_road([other], x, lat, 0.0, z=z) is None

    @SET
    @given(deg=st.floats(0.0, 360.0), s=st.floats(0.55, 0.95), toward_up=st.booleans(), h=rides)
    def prop_d2_spiral_3m(deg, s, toward_up, h):
        road = _helix()
        th = 2.0 * math.pi + math.radians(deg)
        r = 1.4 + th / (2.0 * math.pi)
        ground = 3.0 * th / (2.0 * math.pi)
        off = s if toward_up else -s
        x, y = (r + off) * math.cos(th), (r + off) * math.sin(th)
        want = _nearest_foot(road, x, y, ground)
        hit = gt_geom.project_road([road], x, y, th + math.pi / 2.0, z=ground + h)
        assert hit is not None and abs(hit.dist_m - want[0]) < 1e-6, (hit and hit.dist_m, want)

    @SET
    @given(g=st.floats(0.15, 0.20), crest=st.booleans(), step=st.sampled_from([2.0, 5.0, 10.0, 20.0]),
           frac=st.floats(0.0, 1.0), lat=st.floats(-2.5, 2.5), h=st.floats(0.11, 0.42), west=st.booleans())
    def prop_d3_crest_sag_keeps_road(g, crest, step, frac, lat, h, west):
        z_of, length = _profile(g, crest=crest)
        road = _road_from(z_of, length, step)
        x = frac * length
        for name, hit in _all_snaps([road], x, lat, math.pi if west else 0.0, z_of(x) + h):
            assert hit is not None and hit.road_id == "ramp", (name, x)

    @SET
    @given(d=st.floats(3.5, 30.0), ang=st.floats(20.0, 90.0), up=st.booleans(), h=rides,
           along=st.floats(-3.0, 3.0))
    def prop_d4_overpass(d, ang, up, h, along):
        a = math.radians(ang)
        own = RoadPoly("own", [(-60.0 + 10.0 * i, 0.0) for i in range(13)], 8.0, z=[0.0] * 13)
        pts = [(s * math.cos(a), 0.3 + s * math.sin(a)) for s in range(-60, 61, 10)]
        other = RoadPoly("other", pts, 8.0, z=[d if up else -d] * len(pts))
        for name, hit in _all_snaps([own, other], along, 0.3, 0.0, h):
            assert hit is not None and hit.road_id == "own", (name, hit and hit.road_id)

    @SET
    @given(d=seps, up=st.booleans(), x0=st.floats(30.0, 170.0), h=rides, grade=st.floats(-0.12, 0.12))
    def prop_d5_junction_decks(d, up, x0, h, grade):
        g = jg.graph_from_network(_junction_net(d if up else -d, x0, 2.0, grade))
        assert not g.junctions(), g.junctions()
        g0 = jg.graph_from_network(_junction_net(0.0, x0, 2.0, grade))
        assert len(jg.crossings(_drive_rows(lambda x: grade * x + h), g0)) == 1
        off = jg.crossings(_drive_rows(lambda x: grade * x + (d if up else -d) + h), g0)
        assert off == [], off

    @SET
    @given(pts=st.lists(st.tuples(st.floats(-50, 50), st.floats(-50, 50), st.floats(-20, 20)),
                        min_size=2, max_size=6),
           x=st.floats(-60, 60), y=st.floats(-60, 60), z=st.one_of(st.none(), st.floats(-30, 30)))
    def prop_d6_finite_idempotent(pts, x, y, z):
        roads = [RoadPoly("r", [(p[0], p[1]) for p in pts], 7.0, z=[p[2] for p in pts])]
        a = gt_geom.project_road(roads, x, y, 0.3, z=z)
        b = gt_geom.project_road(roads, x, y, 0.3, z=z)
        assert a == b
        if a is not None:
            for v in (a.offset_m, a.dist_m, a.lane_offset_m, a.curvature, a.heading_err_rad):
                assert math.isfinite(v), a
        net = {"r": {"edges": _edges([(p[0], p[1], p[2]) for p in pts]), "drivability": "1"}}
        g1, g2 = jg.graph_from_network(net), jg.graph_from_network(net)
        assert (g1.nodes, [(e.a, e.b, e.xy, e.z) for e in g1.edges]) == \
            (g2.nodes, [(e.a, e.b, e.xy, e.z) for e in g2.edges])

    PROPS = [prop_d1_stacked_own_deck, prop_d2_spiral_3m, prop_d3_crest_sag_keeps_road, prop_d4_overpass,
             prop_d5_junction_decks, prop_d6_finite_idempotent]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_label_deck_props: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
