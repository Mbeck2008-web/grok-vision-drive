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
from test_painted_lanes_deck_props import HALF, NORTH, RIDES, _decal, _pair  # noqa: E402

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


CHECKS = [
    check_spec_no_second_threshold,
    check_grade_ego_bars_kept,
    check_grade_other_deck_bars_dropped,
    check_grade_overpass_underpass_dropped,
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

    PROPS = [prop_g5_ego_bars_kept_other_deck_dropped]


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
