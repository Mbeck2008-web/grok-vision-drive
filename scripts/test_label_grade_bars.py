#!/usr/bin/env python3
"""Stop bars on a steep grade: kept on the ego's own deck, dropped on another (#297 Fix 3, Skeptic's 152-bar case). CPU.

Skeptic (verdict_8021c18.md, A2): ``PaintedLanes.Z_MAX_M = 3.0`` was an absolute ``|paint z - ego z| <= 3`` on the
car's raw z. On a 13-15 deg grade (23-27%) the ego road's own bar is more than 3 m above / below the car from 11-13 m
ahead, so every ego-road stop bar past that was dropped (clip000: 152 bars in 65 frames, f46-51 ... f208-213, only
present with ``z_max_m=None``). #291 replaced the absolute check with the road-surface rule
(``gt_geom.same_deck``, strictly within ``DECK_DZ_M`` of the car's ground, compared where the paint is, by following
the paint from the car). The rule is the only height gate: ``stop_lines_ahead`` takes no other threshold.

Scene (``_grade_scene``): the ego road is two continuous lane lines (x = +-1.75) on a straight grade, with a stop
bar (x -3..3, perpendicular, on the road surface) at each distance in ``ego_ys``. Optional second deck: the same
road ``dz`` m above / below (2.5-12 m, its lane lines SPLIT the ego lane) with its own bars at ``other_ys``.
Optional overpass / underpass: a road along x crossing at plan y = ``yc``, ``d`` m above / below the ramp surface
there, whose lane lines run across the car's corridor (the same plan shape as a stop bar).

Checks:
G1 13-15 deg (and 20 deg), up and down, rides 0-0.42 m: every ego bar 8-55 m ahead is emitted; at least one of them
   is farther than 3 m in height from the car (the premise the old absolute check dropped; asserted, not assumed).
G2 the same road with a second deck 2.5 / 2.9 / 3.0 / 3.1 / 6 / 12 m above / below carrying its own bars: only the
   ego deck's bars from the ego, only the other deck's from the other deck's car; ungated (``z_max_m=None``) emits
   both (the scene is live, the gate is what removes them).
G3 an overpass / underpass 4-12 m over the ramp at plan y = 5 / 20 / 35 with lines across the corridor: not a bar.
G4 no second threshold: ``z_max_m=3.0`` raises (the gate is gt_geom's or None).
Property (hypothesis, G5): grade 0-20 deg either way, ride, 1-4 bars 5-60 m, other deck 2.5-12 m: ego bars kept,
other deck's dropped, in one scene, from either deck.

Road carriers (``PaintedLanes(decals, roads=...)``, painted_lanes ROAD_CARRIERS). Skeptic's real case is a road
with NO lane paint under the car (clip000 f49-f74 / f181-f215: a 13-15 deg descent painted only at the stop bars):
the paint-only gate has no seed there and drops the road's own bars. The road network centreline (edge middle xyz,
the road dump gt_geom uses) is the ground source. Scenes below have stop bars and NO lane lines unless stated.
G6 unpainted 13/14/15/20 deg grade, up / down: with the road every bar 8-55 m is kept; without it (paint only)
   every one is dropped: paint nothing reached is never seeded (no guess).
G7 25% crest and sag (smooth vertical curves), car anywhere on it, both headings: gated == ungated (one deck), and
   bars > 3 m in height from the car are among them.
G8 a second road 2.5-12 m above / below (standalone, or a garage: the ego road ramps up to it and it runs back over
   the car), each with its own bars: each deck's car gets its own deck's bars only.
G9 an overpass / underpass road 4-12 m over / under the ramp with its own paint across the corridor: not a bar.
G10 seed boundary: a flat road and its bar 1.49 m from the car's ground -> kept, 1.50 m (= DECK_DZ_M) -> dropped,
   both signs (strict gt_geom.same_deck; the road adds no tolerance, the only threshold).
G11 real wcusa spiral 894606 and garage 890825 / 890810, the fixture road network as carriers, no lane paint: a
   bar across the lap / level stacked over / under the car's road 10-22 m ahead is dropped, the car's own is kept.
G13 (hypothesis) unpainted road 0-20 deg either way, 1-4 bars 5-55 m, a second road 2.5-12 m above / below
   (standalone or garage-linked) with its own bars: each deck's car gets its own deck's bars only.
G12 real clip000 (tests/fixtures/painted/clip000_grade_bars.json.gz: Skeptic's poses + paint, 82 on-road bars in
   56 frames incl. the 64 of Breaker's first census) with the wcusa road fixture: every one is kept; and
   ``label_stoplines --roads`` writes all 82 (none without it).
G14 gt_geom.ego_ground_at API: centreline (incl. stacked decks and a garage), future, past_slope, unknown;
   precedence; the past slope is the secant over >= 10 m of past travel, not body pitch, not the last 2 m.
G17 stacked roads: the ego road is the nearest in 3D, not in plan (z=0 / +7 m over one plan line, ego on each; a merge lane
    1 m apart in z; stacked paint both within DECK_DZ_M of the car).
G18 the deck tolerance is gt_geom.DECK_DZ_M (1.5), not spawn_mix.DECK_DZ_M (4.0).
G15 PAST_SLOPE_RANGE_M (3.5 m) from clip000's worst vertical curvature (0.0306 1/m): err < DECK_DZ_M / 2; 15 m fails.
G16 no seed at the car: bar at exactly R kept via the past slope, at R + 0.01 UNKNOWN (withheld, flagged, not
   dropped); no past -> unknown; decided other-deck bars (seeded, or off the past-slope ground) are dropped.
"""
from __future__ import annotations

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

from python.debug.painted_lanes import PaintedLanes  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402

from python.debug import gt_geom  # noqa: E402
from test_painted_lanes_deck_props import (  # noqa: E402
    HALF, NORTH, RIDES, SOUTH, WCUSA, _arc, _decal, _pair, _poses, _profile, _stacked_targets, _wcusa_edges,
)

CLIP000 = ROOT / "tests" / "fixtures" / "painted" / "clip000_grade_bars.json.gz"

DEGS = (13.0, 14.0, 15.0, 20.0)
BAR_YS = (8.0, 15.0, 25.0, 40.0, 55.0)
SEPS = (2.5, 2.9, 3.0, 3.1, 6.0, 12.0)
OLD_ABS_DZ_M = 3.0  # the removed Z_MAX_M: only used to assert the test's premise


def _bar(y, dz, grade):
    z = grade * y + dz
    return _decal([(-3.0, y, z), (3.0, y, z)])


def _grade_scene(grade, ego_ys, dz=None, other_ys=(), cross=None):
    """See the module doc. ``cross`` = (yc, d): a road along x at plan y=yc, d m over the ramp there."""
    out = _pair(lambda y: grade * y, y0=-40.0, y1=80.0, step=5.0)
    out += [_bar(y, 0.0, grade) for y in ego_ys]
    if dz is not None:
        out += _pair(lambda y: grade * y + dz, y0=-40.0, y1=80.0, step=5.0, xs=(-0.5, 3.0))
        out += [_bar(y, dz, grade) for y in other_ys]
    if cross is not None:
        yc, d = cross
        z = grade * yc + d
        for off in (-0.5, 3.0):  # two lines along x, across the car's corridor (the plan shape of a stop bar)
            out.append(_decal([(x, yc + off, z) for x in range(-40, 41, 10)]))
    return out


def _ys(bars):
    return [round(b["y_m"], 1) for b in bars]


def check_spec_no_second_threshold() -> None:
    lanes = PaintedLanes(_grade_scene(0.25, (10.0,)))
    try:
        lanes.stop_lines_ahead((0.0, 0.0, 0.0), NORTH, z_max_m=OLD_ABS_DZ_M)
    except ValueError:
        pass
    else:
        raise AssertionError("z_max_m=3.0 accepted: an absolute |dz| threshold beside gt_geom.DECK_DZ_M")


def check_grade_ego_bars_kept() -> None:
    bad, steep = [], 0
    for deg in DEGS:
        for sign in (1.0, -1.0):
            grade = sign * math.tan(math.radians(deg))
            for h in RIDES:
                lanes = PaintedLanes(_grade_scene(grade, BAR_YS))
                got = _ys(lanes.stop_lines_ahead((0.0, 0.0, h), NORTH))
                steep += sum(abs(grade * y - h) > OLD_ABS_DZ_M for y in got)
                if got != list(BAR_YS):
                    bad.append((deg, sign, h, got))
    print(f"  {len(DEGS) * 2 * len(RIDES)} grade scenes; {steep} kept bars were > {OLD_ABS_DZ_M} m from the car in height", flush=True)
    assert not bad, f"{len(bad)} grade scenes lost ego-road bars, e.g. {bad[:3]}"
    assert steep >= 4 * len(DEGS) * 2 * len(RIDES), steep  # the bars 15-55 m ahead: the premise is exercised


def check_grade_other_deck_bars_dropped() -> None:
    bad, live = [], 0
    other_ys = (12.0, 30.0, 48.0)
    for deg in DEGS:
        for sign in (1.0, -1.0):
            grade = sign * math.tan(math.radians(deg))
            for d in SEPS:
                for up in (True, False):
                    dz = d if up else -d
                    for h in (0.11, 0.42):
                        lanes = PaintedLanes(_grade_scene(grade, BAR_YS, dz, other_ys))
                        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, h), NORTH))
                        raw = _ys(lanes.stop_lines_ahead((0.0, 0.0, h), NORTH, z_max_m=None))
                        live += raw != got
                        if got != list(BAR_YS):
                            bad.append(("ego", deg, sign, dz, h, got))
                        up_lanes = PaintedLanes(_grade_scene(grade, BAR_YS, dz, other_ys))
                        up_got = _ys(up_lanes.stop_lines_ahead((0.0, 0.0, dz + h), NORTH))
                        if up_got != list(other_ys):
                            bad.append(("other", deg, sign, dz, h, up_got))
    print(f"  {len(DEGS) * 2 * len(SEPS) * 4} two-deck grade scenes, {live} emit the other deck's bars ungated", flush=True)
    assert live > 0
    assert not bad, f"{len(bad)} two-deck grade scenes wrong, e.g. {bad[:3]}"


def check_grade_overpass_underpass_dropped() -> None:
    bad = []
    for deg in (13.0, 15.0, 20.0):
        for sign in (1.0, -1.0):
            grade = sign * math.tan(math.radians(deg))
            for yc in (5.0, 20.0, 35.0):
                for d in (4.0, 6.0, 12.0):
                    for up in (True, False):
                        scene = _grade_scene(grade, (12.0, 50.0), cross=(yc, d if up else -d))
                        lanes = PaintedLanes(scene)
                        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH))
                        raw = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH, z_max_m=None))
                        if got != [12.0, 50.0] or len(raw) <= len(got):
                            bad.append((deg, sign, yc, d, up, got, raw))
    assert not bad, f"{len(bad)} overpass / underpass grade scenes wrong, e.g. {bad[:3]}"


# ------------------------------------------------------------ road carriers (G6-G12)


def _lanes(decals, roads=None):
    """``PaintedLanes(decals, roads=roads)``. Pre-fix code has no ``roads``: it is built from the paint alone, so a
    fail-first run on it reports the dropped bars (the real assertion), not a TypeError."""
    try:
        return PaintedLanes(decals, roads=roads)
    except TypeError:
        return PaintedLanes(decals)


def _net(*polylines):
    """A road dump: each polyline [(x, y, z), ...] is one road's edge middles."""
    return {"road_network": {f"r{k}": {"edges": [{"middle": [float(v) for v in p]} for p in pl]}
                             for k, pl in enumerate(polylines)}}


def _road(z_of_y, y0=-40.0, y1=120.0, step=4.0, x=0.0):
    n = int(round((y1 - y0) / step))
    return [(x, y0 + (y1 - y0) * i / n, z_of_y(y0 + (y1 - y0) * i / n)) for i in range(n + 1)]


def _bars_on(z_of_y, ys):
    return [_decal([(-3.0, y, z_of_y(y)), (3.0, y, z_of_y(y))]) for y in ys]


def check_unpainted_grade_bars_kept_via_road() -> None:
    bad = []
    for deg in DEGS:
        for sign in (1.0, -1.0):
            g = sign * math.tan(math.radians(deg))
            z = lambda y, g=g: g * y  # noqa: E731
            for h in RIDES:
                bars = _bars_on(z, BAR_YS)
                got = _ys(_lanes(bars, _net(_road(z))).stop_lines_ahead((0.0, 0.0, h), NORTH))
                alone = _ys(_lanes(bars).stop_lines_ahead((0.0, 0.0, h), NORTH))
                if got != list(BAR_YS) or alone != []:
                    bad.append((deg, sign, h, got, alone))
    assert not bad, f"{len(bad)} unpainted grade scenes wrong (with road, paint alone), e.g. {bad[:3]}"


def check_crest_and_sag_via_road() -> None:
    bad, steep, n, live = [], 0, 0, 0
    for crest in (True, False):
        z, length = _profile(0.25, crest=crest)
        ys = [y for y in range(-10, int(length) + 30, 9)]
        net = _net(_road(z, y0=-60.0, y1=length + 60.0, step=4.0))
        for frac in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            y = -20.0 + frac * (length + 20.0)
            for south in (False, True):
                lanes = _lanes(_bars_on(z, ys), net)
                pos = (0.0, y, z(y) + 0.25)
                d = SOUTH if south else NORTH
                got = _ys(lanes.stop_lines_ahead(pos, d))
                raw = _ys(lanes.stop_lines_ahead(pos, d, z_max_m=None))
                n += 1
                sgn = -1.0 if south else 1.0
                steep += sum(abs(z(y + sgn * b) - z(y)) > OLD_ABS_DZ_M for b in got)
                live += bool(raw)
                if got != raw:
                    bad.append(("crest" if crest else "sag", round(y, 1), south, got, raw))
    print(f"  {n} crest / sag poses, {steep} kept bars > {OLD_ABS_DZ_M} m in height from the car", flush=True)
    assert not bad, f"{len(bad)} crest / sag poses lost bars on the one deck, e.g. {bad[:3]}"
    assert steep >= 20 and live >= n - 2, (steep, live, n)  # only y=-20 heading south has no bar ahead


def _two_deck_net(g, dz, linked):
    ego = lambda y: g * y  # noqa: E731
    other = lambda y: g * y + dz  # noqa: E731
    if not linked:
        return _net(_road(ego), _road(other, x=0.5)), ego, other
    ramp_len = abs(dz) / 0.18
    up = _road(ego, y0=-40.0, y1=60.0) + [(0.0, 60.0 + t, g * (60.0 + t) + dz * t / ramp_len)
                                           for t in [ramp_len * k / 8 for k in range(1, 9)]]
    back = _road(other, y0=-40.0, y1=60.0 + ramp_len, x=0.5)
    return _net(up, back), ego, other


def check_two_decks_via_road() -> None:
    bad, live = [], 0
    other_ys = (12.0, 30.0, 48.0)
    for deg in (13.0, 15.0, 20.0):
        for sign in (1.0, -1.0):
            g = sign * math.tan(math.radians(deg))
            for d in SEPS:
                for up in (True, False):
                    dz = d if up else -d
                    for linked in (False, True):
                        net, ego, other = _two_deck_net(g, dz, linked)
                        decals = _bars_on(ego, BAR_YS) + _bars_on(other, other_ys)
                        lanes = _lanes(decals, net)
                        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH))
                        top = _ys(lanes.stop_lines_ahead((0.0, 0.0, dz + 0.25), NORTH))
                        live += len(_ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH, z_max_m=None))) > len(got)
                        if got != list(BAR_YS) or top != list(other_ys):
                            bad.append((deg, sign, dz, linked, got, top))
    assert live > 0
    assert not bad, f"{len(bad)} two-deck road scenes wrong (ego, other), e.g. {bad[:3]}"


def check_overpass_via_road() -> None:
    bad = []
    for deg in (13.0, 15.0, 20.0):
        for sign in (1.0, -1.0):
            g = sign * math.tan(math.radians(deg))
            ego = lambda y, g=g: g * y  # noqa: E731
            for yc in (5.0, 20.0, 35.0):
                for d in (4.0, 6.0, 12.0):
                    for up in (True, False):
                        zc = g * yc + (d if up else -d)
                        cross = [(x, yc, zc) for x in range(-60, 61, 4)]
                        paint = _bars_on(ego, (12.0, 50.0)) + [
                            _decal([(x, yc + off, zc) for x in range(-40, 41, 10)]) for off in (-0.5, 3.0)]
                        lanes = _lanes(paint, _net(_road(ego), cross))
                        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH))
                        if got != [12.0, 50.0]:
                            bad.append((deg, sign, yc, d, up, got))
    assert not bad, f"{len(bad)} overpass / underpass road scenes wrong, e.g. {bad[:3]}"


def check_road_seed_boundary() -> None:
    """Flat road (carrier) with a bar 20 m ahead, both at z=10: kept iff |road z - car ground| < DECK_DZ_M (strict:
    1.49 kept, 1.50 dropped), both signs. The road adds no tolerance of its own. (Passes on paint-only code too: the
    bar seeds itself on a flat road; the boundary is gt_geom's, unchanged.)"""
    D = gt_geom.DECK_DZ_M
    flat = lambda y: 10.0  # noqa: E731
    for dz, ok in ((0.0, True), (D - 0.01, True), (-(D - 0.01), True), (D, False), (-D, False),
                   (D + 0.01, False), (-(D + 0.01), False)):
        lanes = _lanes(_bars_on(flat, (20.0,)), _net(_road(flat)))
        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 10.0 + gt_geom.EGO_RIDE_M - dz), NORTH))
        assert got == ([20.0] if ok else []), (dz, got)


def _subnet(net, center, r=260.0):
    out = {}
    for rid, road in net.items():
        ed = road.get("edges") or []
        if any(math.hypot(e["middle"][0] - center[0], e["middle"][1] - center[1]) <= r for e in ed):
            out[rid] = road
    return {"road_network": out}


def check_real_spiral_garage_via_road() -> None:
    edges = _wcusa_edges("894606", "890825", "890810")
    if edges is None:
        skip_check("road_carriers_real", "west_coast_usa road fixture missing")
        return
    net = json.load(gzip.open(WCUSA))["road_network"]
    sp, lo, hi = edges["894606"], edges["890825"], edges["890810"]
    bad, n, live = [], 0, 0
    for own, others, every, sel in ((sp, [sp], 6, lambda s, t, k: abs(s[k] - s[t]) > 20.0),
                                    (lo, [hi], 3, lambda s, t, k: True)):
        roads = _subnet(net, own[len(own) // 2]["middle"])
        s = _arc(own)
        for i, m, d in _poses(own, every=every):
            for t, e, k in _stacked_targets(own, others, s, i):
                if not sel(s, t, k):
                    continue
                pos = (m[0], m[1], m[2] + gt_geom.EGO_RIDE_M)
                other_bar = _decal([tuple(e[k]["left"]), tuple(e[k]["right"])])
                own_bar = _decal([tuple(own[t]["left"]), tuple(own[t]["right"])])
                want = _ys(PaintedLanes([own_bar]).stop_lines_ahead(pos, d, z_max_m=None))
                lanes = _lanes([own_bar, other_bar], roads)
                got = _ys(lanes.stop_lines_ahead(pos, d))
                raw = _ys(lanes.stop_lines_ahead(pos, d, z_max_m=None))
                n += 1
                live += len(raw) > len(want)
                if got != want:
                    bad.append((round(m[0], 1), round(m[1], 1), round(m[2], 1), got, want, raw))
    print(f"  {n} real stacked bar cases with road carriers, {live} emit the other deck's bar ungated", flush=True)
    assert n >= 20 and live >= 10, (n, live)
    assert not bad, f"{len(bad)} of {n} real stacked cases wrong (got, own-bar oracle, ungated), e.g. {bad[:2]}"


def check_real_clip000_grade_bars() -> None:
    if not CLIP000.exists() or not WCUSA.exists():
        skip_check("clip000_grade_bars", "clip000 / west_coast_usa fixture missing")
        return
    fx = json.load(gzip.open(CLIP000, "rt"))
    lanes = _lanes(fx["decals"], json.load(gzip.open(WCUSA)))
    lost, lost64, total, total64 = [], 0, 0, 0
    for fr in fx["frames"]:
        got = [b["y_m"] for b in lanes.stop_lines_ahead(fr["pos"], fr["dir"])]
        for y in fr["bars_y"]:
            total += 1
            ok = any(abs(g - y) <= 0.15 for g in got)
            if not ok:
                lost.append((fr["i"], y))
                lost64 += y in fr["the64"]
        total64 += len(fr["the64"])
    print(f"  clip000: {total} on-road bars in {len(fx['frames'])} frames ({total64} = the first census), "
          f"{len(lost)} dropped ({lost64} of the {total64})", flush=True)
    assert total == 82 and total64 == 64, (total, total64)
    assert not lost, f"{len(lost)} of {total} clip000 on-road grade bars dropped ({lost64} of the 64), e.g. {lost[:6]}"


def check_label_stoplines_roads_flag() -> None:
    """``label_stoplines --roads <road dump>`` writes clip000's 82 on-road grade bars; without ``--roads`` (paint only,
    the pre-fix labels) none of them is written."""
    if not CLIP000.exists() or not WCUSA.exists():
        skip_check("label_stoplines_roads", "clip000 / west_coast_usa fixture missing")
        return
    import tempfile

    import label_stoplines

    fx = json.load(gzip.open(CLIP000, "rt"))
    found = {}
    for flag in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state.jsonl").write_text("".join(
                json.dumps({"t": k, "map": fx["map"], "pos": fr["pos"], "dir": fr["dir"]}) + "\n"
                for k, fr in enumerate(fx["frames"])))
            (root / "decals.json").write_text(json.dumps(fx["decals"]))
            argv = [str(root), "--decals", str(root / "decals.json")] + (["--roads", str(WCUSA)] if flag else [])
            assert label_stoplines.main(argv) == 0
            rows = [json.loads(x) for x in (root / "stoplines.jsonl").read_text().splitlines() if x]
        hit = 0
        for fr, row in zip(fx["frames"], rows):
            ys = [b["y_m"] for b in row["bars"] if b.get("src") == "stop_line"]
            hit += sum(any(abs(g - y) <= 0.15 for g in ys) for y in fr["bars_y"])
        found[flag] = hit
    assert found == {True: 82, False: 0}, found


# ------------------------------------------------------------ ground helper + fallback range (G14-G16)


def check_ground_helper_api() -> None:
    """gt_geom.ego_ground_at(points, pos, direction, *, centrelines, future, past, range_m) -> (z, source)."""
    g = gt_geom
    assert g.GROUND_SOURCES == ("centreline", "future", "past_slope", "unknown")
    ramp = _net(_road(lambda y: 0.25 * y))
    z, src = g.ego_ground_at([(0.0, 10.0), (0.0, 60.0), (40.0, 0.0)], (0.0, 0.0, 0.25), NORTH, centrelines=ramp)
    assert src == ["centreline", "centreline", "unknown"] and abs(z[0] - 2.5) < 1e-6 and abs(z[1] - 15.0) < 1e-6
    assert math.isnan(z[2])
    # two parallel roads 3.0 m apart in z at the same plan: the car's own deck, from either deck
    two = _net(_road(lambda y: 0.0), _road(lambda y: 3.0, x=0.3))
    for car_z, want in ((0.25, 0.0), (3.25, 3.0)):
        z, src = g.ego_ground_at([(0.0, 30.0)], (0.0, 0.0, car_z), NORTH, centrelines=two)
        assert src == ["centreline"] and abs(z[0] - want) < 1e-6, (car_z, z)
    # garage: the ego road ramps up to the upper level, which runs back over the car: still the ego's own deck
    net, ego, other = _two_deck_net(0.0, 3.0, True)
    z, src = g.ego_ground_at([(0.0, 20.0)], (0.0, 0.0, 0.25), NORTH, centrelines=net)
    assert src == ["centreline"] and abs(z[0]) < 1e-6, z
    # ... even where the upper level (x = 0.5) is the plan-nearest road: the deck is the one reached first
    z, src = g.ego_ground_at([(0.4, 20.0)], (0.0, 0.0, 0.25), NORTH, centrelines=net)
    assert src == ["centreline"] and abs(z[0]) < 1e-6, ("plan-nearest deck", z)
    # precedence: centreline > future > past_slope; future = first later pose within 2 m
    fut = [(0.0, 5.0, 1.25), (0.0, 10.0, 2.25), (0.0, 10.0, 9.25)]
    past = [(0.0, -12.0, -2.75), (0.0, -6.0, -1.25)]
    z, src = g.ego_ground_at([(0.0, 10.0), (0.0, 2.0)], (0.0, 0.0, 0.25), NORTH, future=fut, past=past)
    assert src == ["future", "past_slope"] and abs(z[0] - 2.0) < 1e-6 and abs(z[1] - 0.5) < 1e-6, (z, src)
    z, src = g.ego_ground_at([(0.0, 10.0)], (0.0, 0.0, 0.25), NORTH, centrelines=ramp, future=fut)
    assert src == ["centreline"], src
    # past slope: secant over the first sample >= PAST_SLOPE_WINDOW_M back (not the last 2 m, not body pitch)
    kink = [(0.0, -10.0, -4.75), (0.0, -2.0, 0.25)]  # 50% over 10 m, flat over the last 2 m
    pitched = (0.0, 1.0, -0.6)  # body pitch says downhill: must be ignored
    R = g.PAST_SLOPE_RANGE_M
    z, src = g.ego_ground_at([(0.0, R), (0.0, R + 0.01), (0.0, -0.5)], (0.0, 0.0, 0.25), pitched, past=kink)
    assert src == ["past_slope", "unknown", "unknown"] and abs(z[0] - 0.5 * R) < 1e-6, (z, src)
    z, src = g.ego_ground_at([(0.0, 2.0)], (0.0, 0.0, 0.25), NORTH, past=[(0.0, -5.0, 0.25)])  # < 10 m of history
    assert src == ["unknown"], src
    z, src = g.ego_ground_at([(0.0, 2.0)], (0.0, 0.0, None), NORTH, past=kink)
    assert src == ["unknown"] and math.isnan(z[0])


def check_fallback_range_from_curvature() -> None:
    """PAST_SLOPE_RANGE_M holds the past-slope error under DECK_DZ_M / 2 at clip000's worst vertical curvature:
    err(R) = 0.5 * kappa * (R^2 + R * W) (secant slope = z' at W/2 behind the car). 15 m would not."""
    g = gt_geom
    k, W, D = g.PAST_SLOPE_KAPPA_MAX, g.PAST_SLOPE_WINDOW_M, g.DECK_DZ_M / 2.0
    err = lambda r: 0.5 * k * (r * r + r * W)  # noqa: E731
    r_max = (-W + math.sqrt(W * W + 8.0 * D / k)) / 2.0
    assert abs(k - 0.0306) < 1e-9 and W == 10.0
    assert err(g.PAST_SLOPE_RANGE_M) < D <= err(15.0) and g.PAST_SLOPE_RANGE_M <= r_max < g.PAST_SLOPE_RANGE_M + 0.5
    assert 0.5 * k * 15.0 ** 2 > D  # the simple form fails at 15 m too


def check_stacked_roads_nearest_in_3d() -> None:
    """Where roads stack, the ego road is the one nearest in 3D, not in plan. (a) two centrelines over the same plan
    line, z = 0 and +7 m: the ego on each in turn gets its own deck's z, on a flat road and on a 13 deg grade, whatever
    the plan offset of the query. (b) two roads of ONE deck 1 m apart in z (a merge lane), the other one the plan-nearer
    to the query: the road at the car's height still wins. (c) PaintedLanes: two stacked decks that both pass
    same_deck of the car's ground (z -0.95 and +0.55 around a car at 0): the nearer in 3D is the ego's, kept, and the
    other is dropped as stacked over it, though the other is the plan-nearer."""
    g = gt_geom
    for slope in (0.0, math.tan(math.radians(13.0))):
        net = _net(_road(lambda y, s=slope: s * y), _road(lambda y, s=slope: s * y + 7.0))
        for car_z, base in ((0.25, 0.0), (7.25, 7.0)):
            for qx in (-0.4, 0.0, 0.4):
                z, src = g.ego_ground_at([(qx, 6.0), (qx, 30.0)], (0.0, 0.0, car_z), NORTH, centrelines=net)
                want = [base + slope * 6.0, base + slope * 30.0]
                assert src == ["centreline"] * 2 and all(abs(a - b) < 1e-6 for a, b in zip(z, want)), (slope, car_z, qx, z)
    two = _net(_road(lambda y: 0.0), _road(lambda y: 1.0, x=0.5))  # 1 m apart in z: one deck (< DECK_DZ_M)
    for car, qx, want in (((0.5, 0.0, 1.25), 0.1, 1.0), ((0.0, 0.0, 0.25), 0.4, 0.0)):  # the other road is plan-nearer
        z, src = g.ego_ground_at([(qx, 30.0)], car, NORTH, centrelines=two)
        assert src == ["centreline"] and abs(z[0] - want) < 1e-6, ("merge", car, qx, z)
    near = [_decal([(-3.0, 0.9, -0.95), (3.0, 0.9, -0.95)]), _decal([(-3.0, 1.0, 0.55), (3.0, 1.0, 0.55)])]
    got = _ys(PaintedLanes(near).stop_lines_ahead((0.0, 0.0, 0.25), NORTH))
    assert len(got) == 1 and abs(got[0] - 1.0) < 0.05, ("paint nearest in 3D", got)


def check_deck_threshold_is_gt_geom() -> None:
    """The deck tolerance is gt_geom.DECK_DZ_M (1.5 m); spawn_mix.DECK_DZ_M (4.0 m, an overpass-pair detector) is a
    different constant and nothing here or in the code under test may read it."""
    import re
    import python.debug.painted_lanes as pl

    assert gt_geom.DECK_DZ_M == 1.5 and pl.Z_MAX_M == gt_geom.DECK_DZ_M
    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/test_label_grade_bars.py", "scripts/test_painted_lanes_deck_props.py",
                "python/debug/painted_lanes.py", "python/debug/gt_geom.py", "scripts/label_stoplines.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+[\w.]*spawn_mix", src, re.M), f"{rel} imports spawn_mix"
    assert "DECK_DZ_M" in (root / "scripts/test_label_grade_bars.py").read_text(encoding="utf-8").replace("spawn_mix.DECK_DZ_M", "")


def _steep(ys):
    """A 50% ramp painted only at bars ``ys`` (no paint at the car's height: no seed)."""
    return _bars_on(lambda y: 0.5 * y, ys)


def check_fallback_boundary_unknown_not_dropped() -> None:
    """No paint / road at the car's height: a bar at exactly PAST_SLOPE_RANGE_M on the past-slope ground is labelled,
    at R + 0.01 it is UNKNOWN (withheld: in last_unknown_bars, not in bars), never dropped; without a past every
    undecidable bar is unknown. With a seed at the car, a dropped bar is decided (no unknown)."""
    R = gt_geom.PAST_SLOPE_RANGE_M
    past = [(0.0, -10.0, -4.75), (0.0, -2.0, 0.25)]
    for y, kept in ((R, True), (R + 0.01, False)):
        lanes = PaintedLanes(_steep((y, 20.0)))
        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH, past=past))
        unk = _ys(lanes.last_unknown_bars)
        want = [round(y, 1)] if kept else []
        assert got == want and unk == ([20.0] if kept else [round(y, 1), 20.0]), (y, got, unk)
        assert all(b["deck"] == "unknown" for b in lanes.last_unknown_bars)
    lanes = PaintedLanes(_steep((R, 20.0)))
    got = _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH))
    assert got == [] and _ys(lanes.last_unknown_bars) == [round(R, 1), 20.0], (got, lanes.last_unknown_bars)
    # past slope says 50% up, the paint at R is on a different deck (5 m under it): decided -> dropped, not unknown
    lanes = PaintedLanes([_decal([(-3.0, R, 0.5 * R - 5.0), (3.0, R, 0.5 * R - 5.0)])])
    assert _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH, past=past)) == []
    # seeded (lane paint at the car): another deck's bar is decided -> dropped, nothing unknown
    lanes = PaintedLanes(_grade_scene(0.0, (12.0,), 3.0, (30.0,)))
    assert _ys(lanes.stop_lines_ahead((0.0, 0.0, 0.25), NORTH, past=past)) == [12.0]
    assert lanes.last_unknown_bars == []


CHECKS = [
    check_spec_no_second_threshold,
    check_grade_ego_bars_kept,
    check_grade_other_deck_bars_dropped,
    check_grade_overpass_underpass_dropped,
    check_unpainted_grade_bars_kept_via_road,
    check_crest_and_sag_via_road,
    check_two_decks_via_road,
    check_overpass_via_road,
    check_road_seed_boundary,
    check_real_spiral_garage_via_road,
    check_real_clip000_grade_bars,
    check_label_stoplines_roads_flag,
    check_ground_helper_api,
    check_stacked_roads_nearest_in_3d,
    check_deck_threshold_is_gt_geom,
    check_fallback_range_from_curvature,
    check_fallback_boundary_unknown_not_dropped,
]

PROPS: list = []

if given is not None:
    SET = settings(max_examples=150, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])

    @SET
    @given(deg=st.floats(0.0, 20.0), down=st.booleans(), h=st.floats(0.11, 0.42),
           ys=st.lists(st.integers(5, 60), min_size=1, max_size=4, unique=True),
           d=st.floats(2.5, 12.0), up=st.booleans(), second=st.booleans(),
           oys=st.lists(st.integers(6, 58), min_size=1, max_size=3, unique=True))
    def prop_g5_ego_bars_kept_other_deck_dropped(deg, down, h, ys, d, up, second, oys):
        grade = (-1.0 if down else 1.0) * math.tan(math.radians(deg))
        ego_ys = sorted(float(y) for y in ys)
        # Bars closer than the 0.5 m merge distance would fuse into one row: keep every pair >= 1 m apart.
        other_ys = sorted(float(y) + 0.5 for y in oys if all(abs(y + 0.5 - e) >= 1.0 for e in ego_ys))
        dz = (d if up else -d) if second else None
        lanes = PaintedLanes(_grade_scene(grade, ego_ys, dz, other_ys if second else ()))
        got = _ys(lanes.stop_lines_ahead((0.0, 0.0, h), NORTH))
        assert got == ego_ys, (got, ego_ys)
        if second and other_ys:
            up_got = _ys(lanes.stop_lines_ahead((0.0, 0.0, dz + h), NORTH))
            assert up_got == [round(y, 1) for y in other_ys], (up_got, other_ys)

    @SET
    @given(deg=st.floats(0.0, 20.0), down=st.booleans(), h=st.floats(0.11, 0.42),
           ys=st.lists(st.integers(5, 55), min_size=1, max_size=4, unique=True),
           d=st.floats(2.5, 12.0), up=st.booleans(), linked=st.booleans(),
           oys=st.lists(st.integers(6, 54), min_size=1, max_size=3, unique=True))
    def prop_g13_unpainted_road_ego_bars_kept_other_deck_dropped(deg, down, h, ys, d, up, linked, oys):
        g = (-1.0 if down else 1.0) * math.tan(math.radians(deg))
        ego_ys = sorted(float(y) for y in ys)
        other_ys = sorted(float(y) + 0.5 for y in oys if all(abs(y + 0.5 - e) >= 1.0 for e in ego_ys))
        dz = d if up else -d
        net, ego, other = _two_deck_net(g, dz, linked)
        lanes = _lanes(_bars_on(ego, ego_ys) + _bars_on(other, other_ys), net)
        assert _ys(lanes.stop_lines_ahead((0.0, 0.0, h), NORTH)) == ego_ys
        assert _ys(lanes.stop_lines_ahead((0.0, 0.0, dz + h), NORTH)) == [round(y, 1) for y in other_ys]

    PROPS = [prop_g5_ego_bars_kept_other_deck_dropped, prop_g13_unpainted_road_ego_bars_kept_other_deck_dropped]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_label_grade_bars: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
