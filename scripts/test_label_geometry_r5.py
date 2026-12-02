#!/usr/bin/env python3
"""#297 r5: Breaker's adversarial findings on 41f7d2d as fail-first tests (stop bars, ego_lane, signs).

Offline, CPU only, synthetic decals and tracks. Counterexamples copied from
/workspace/swarm/swarm-4/p297-adv (FINDINGS.md, test_p297_props.py, mutants_p297.log).
"""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from synth_roads_fixture import write_roads  # noqa: E402  (the CLI fails closed without lane ribbons)

import python.collect.signal_labels as sl  # noqa: E402
import python.debug.painted_lanes as pl  # noqa: E402
from python.debug.painted_lanes import PaintedLanes  # noqa: E402

HALF = 1.75


def _line(pts, z=0.0, material="line_white"):
    return {"material": material, "nodes": [[float(x), float(y), float(z), 0.15] for x, y in pts]}


def _road(z=0.0):
    ys = [float(y) for y in range(-10, 61, 2)]
    return [_line([(-HALF, y) for y in ys], z), _line([(HALF, y) for y in ys], z)]


def _straight(n=40, step=2.0, z=0.0):
    return [{"t": float(k), "ego": {"pos": [0.0, step * k, z], "dir": [0.0, 1.0, 0.0]}} for k in range(n)]


def _flag(decals, states):
    import label_stoplines as ls

    return ls.flag_ego_lane([ls.label_row(PaintedLanes(decals), states[0])], states, deck_dz_m=1.5)[0]


def _bar(row, y):
    got = [b for b in row["bars"] if abs(b["y_m"] - y) < 0.05]
    assert len(got) == 1, (y, row["bars"])
    return got[0]


def check_other_deck_bar_is_not_ego_lane() -> None:
    """Fix 4 (Breaker I20): a perpendicular bar under/over the car's track on another deck is not ego_lane.

    The deck separation is passed explicitly (deck_dz_m=1.5, gt_geom on #291): the gate is half of it."""
    import label_stoplines as ls

    def flag(decals, states, deck):
        return ls.flag_ego_lane([ls.label_row(PaintedLanes(decals), states[0])], states, deck_dz_m=deck)[0]

    for dz, y in ((-1.0, 5.0), (-2.7, 20.0), (-0.76, 12.0), (+0.8, 8.0)):  # Breaker's minimal case first
        b = _bar(flag(_road(0.0) + [_line([(-2.5, y), (2.5, y)], z=dz)], _straight(), 1.5), y)
        assert b["ego_lane"] is False, (dz, y, b)
    for dz in (-0.15, -0.74, +0.56, +0.74):  # the ego road (+0.56: clip003 f192, measured)
        b = _bar(flag(_road(0.0) + [_line([(-2.5, 15.0), (2.5, 15.0)], z=dz)], _straight(), 1.5), 15.0)
        assert b["ego_lane"] is True, (dz, b)
    assert ls.same_deck(0.0, 0.75, deck_dz_m=1.5) and not ls.same_deck(0.0, 0.751, deck_dz_m=1.5)
    assert not ls.same_deck(-1.0, 0.0, deck_dz_m=1.5) and ls.same_deck(-1.0, 0.0, deck_dz_m=4.0)
    # The gate is opt-in at the call site: without deck_dz_m the 2-D rule is unchanged.
    b = _bar(flag(_road(0.0) + [_line([(-2.5, 5.0), (2.5, 5.0)], z=-1.0)], _straight(), None), 5.0)
    assert b["ego_lane"] is True, b
    # On a 10% grade the gate follows the track, not the car's own height.
    ramp = [{"t": float(k), "ego": {"pos": [0.0, 2.0 * k, 0.2 * k], "dir": [0.0, 1.0, 0.0]}} for k in range(40)]
    b = _bar(flag([_line([(-2.5, 20.0), (2.5, 20.0)], z=2.0 - 0.15)], ramp, 1.5), 20.0)
    assert b["ego_lane"] is True, b
    # The CLI is the one place the value lives (TODO(#291) gt_geom.DECK_DZ_M = 1.5).
    src = (ROOT / "scripts" / "label_stoplines.py").read_text(encoding="utf-8")
    assert src.count("deck_dz_m=1.5") == 1 and "TODO(#291): gt_geom.DECK_DZ_M" in src
    assert "spawn_mix" not in src
    print("  deck_dz_m=1.5: dz -1.0/-2.7/-0.76/+0.8 under/over the track -> False; -0.74..+0.74 and the ramp -> True")


def check_multinode_stop_line_is_one_bar() -> None:
    """Fix 2/4 (Breaker I15): a straight 3+-node stop line is the whole polyline, not its middle piece."""
    for pts in ([(-3.0, 5.0), (0.0, 5.0), (3.0, 5.0)],
                [(-3.0 + 1.5 * k, 12.0) for k in range(5)],
                [(3.0, 9.0), (0.0, 9.0), (-3.0, 9.0)]):  # drawn right to left (mutant P8)
        y = pts[0][1]
        b = _bar(_flag(_road() + [_line(pts)], _straight()), y)
        assert abs(b["x0"] + 3.0) < 1e-6 and abs(b["x1"] - 3.0) < 1e-6, b
        assert b["xa"] == b["x0"] and b["xb"] == b["x1"] and b["x0"] < b["x1"], b
        assert b["ego_lane"] is True, b
    # A curving multi-node stroke is not chained past its bend.
    bend = [(-3.0, 20.0), (0.0, 20.0), (1.5, 21.5), (2.0, 24.0)]
    bars = PaintedLanes(_road() + [_line(bend)]).stop_lines_ahead([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    near = [b for b in bars if 19.0 < b["y_m"] < 21.0]
    assert near and all(b["x1"] < 1.5 for b in near), near
    print("  3- and 5-node bars (and right-to-left) span x -3..3 and are ego_lane; a bend stops the chain")


def check_right_to_left_two_node_bar() -> None:
    """Mutant P8: a 2-node bar drawn right to left still has x0 < x1 and spans the car."""
    b = _bar(_flag(_road() + [_line([(2.5, 15.0), (-2.5, 15.0)])], _straight()), 15.0)
    assert b["x0"] == -2.5 and b["x1"] == 2.5 and b["xa"] == -2.5 and b["ego_lane"] is True, b
    print("  2-node bar drawn right to left: x0=-2.5, x1=2.5, ego_lane True")


def check_bar_z_is_its_own_decal() -> None:
    """Fix 13 (Breaker I18): two bars 0.25 m apart in plan at z 0 and +1.0 each keep their own z."""
    bars = PaintedLanes(_road() + [_line([(-2.0, 15.0), (2.0, 15.0)], z=0.0),
                                   _line([(-2.0, 15.25), (2.0, 15.25)], z=1.0)]).stop_lines_ahead([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    by = {round(b["y_m"], 2): b for b in bars}
    assert abs(by[15.0]["z"]) < 1e-9 and abs(by[15.25]["z"] - 1.0) < 1e-9 and abs(by[15.25]["dz"] - 1.0) < 1e-9, bars
    # Identical plan (stacked decks): the car's own height still wins.
    stacked = PaintedLanes(_road() + [_line([(-2.0, 15.0), (2.0, 15.0)], z=4.0),
                                      _line([(-2.0, 15.0), (2.0, 15.0)], z=0.0)]).stop_lines_ahead([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert len(stacked) == 1 and abs(stacked[0]["z"]) < 1e-9, stacked
    print("  bars 0.25 m apart at z 0 / +1.0 keep their own z; identical-plan stack keeps the car's deck")


def check_bar_z_match_radius() -> None:
    """Mutant P5: a bar point 0.2 m from its decal still gets z (decal width); 0.35 m away gets None."""
    paint = PaintedLanes([_line([(-2.0, 15.0), (2.0, 15.0)], z=0.7)])
    assert pl.BAR_Z_MATCH_M == 0.3
    near = paint._with_z([{"y_m": 15.2}], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])[0]
    far = paint._with_z([{"y_m": 15.35}], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])[0]
    assert abs(near["z"] - 0.7) < 1e-9 and far["z"] is None, (near, far)
    print("  _with_z: 0.20 m from the decal -> z 0.7; 0.35 m -> None")


def check_skew_boundary_is_pinned() -> None:
    """Mutants P1/P2/P3: the STOP_BAR_MAX_SKEW_DEG boundary belongs to stop_line, just past it is a mask."""
    assert pl.STOP_BAR_MAX_SKEW_DEG == 20.0
    car = ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])

    def stroke(deg):
        s = math.radians(deg)
        return PaintedLanes([_line([(-3.0 * math.cos(s), 15.0 - 3.0 * math.sin(s)), (3.0 * math.cos(s), 15.0 + 3.0 * math.sin(s))])])

    for deg, want in ((19.5, "bar"), (20.5, "mask"), (24.0, "mask")):
        p = stroke(deg)
        bars, masks = p.stop_lines_ahead(*car), p.masked_cross_paint(*car)
        assert (len(bars), len(masks)) == ((1, 0) if want == "bar" else (0, 1)), (deg, bars, masks)
    # Exactly at the limit (the stroke's own computed skew): a stop bar, and not also a mask.
    p = stroke(20.0)
    skew = (p.stop_lines_ahead(*car) + p.masked_cross_paint(*car))[0]["skew_deg"]
    old = pl.STOP_BAR_MAX_SKEW_DEG
    try:
        pl.STOP_BAR_MAX_SKEW_DEG = skew
        bars, masks = p.stop_lines_ahead(*car), p.masked_cross_paint(*car)
    finally:
        pl.STOP_BAR_MAX_SKEW_DEG = old
    assert len(bars) == 1 and masks == [], (skew, bars, masks)
    print("  skew 19.5 bar, 20.5/24 mask; exactly at the limit: bar only")


def _teleport_states():
    pre = [(0.0, 2.0 * k) for k in range(6)] + [(2.0 * k, 10.0) for k in range(1, 26)]  # turns right at y=10
    post = [(-50.0 - 2.0 * k, 50.0 + 0.8 * k) for k in range(10)]  # respawned far away
    dirs = [[0.0, 1.0, 0.0]] * 6 + [[1.0, 0.0, 0.0]] * 25 + [[-1.0, 0.4, 0.0]] * 10
    return [{"t": float(k), "ego": {"pos": [x, y, 0.0], "dir": dirs[k]}} for k, (x, y) in enumerate(pre + post)]


def check_teleport_is_not_driving() -> None:
    """Breaker I7/I21: the chord across a respawn / clock jump is not 'drove past'."""
    states = _teleport_states()
    b = _bar(_flag(_road() + [_line([(-2.5, 30.0), (2.5, 30.0)])], states), 30.0)
    assert b["ego_lane"] is not True, b
    rows = [{"t": 0.0, "signs": [{"cls": "stop_sign", "x": 0.0, "y": 30.0}]}] + [{"t": float(k), "signs": []} for k in range(1, len(states))]
    got = sl.flag_ego_approach(rows, states)[0]["signs"][0]["ego_approach"]
    assert got is not True, got
    track = [(0.0, 0.0), (0.0, 5.0), (0.0, 5.0 + sl.TRACK_JUMP_M + 0.1), (0.0, 30.0)]
    assert sl.future_track(track, 0) == [(0.0, 0.0), (0.0, 5.0)]
    print("  respawn chord: bar and sign at (0,30) not on the approach; track cut at the jump")


def check_nan_inputs() -> None:
    """Breaker I2/I6/I13b/I19: NaN sign -> None; NaN/inf pose -> skipped with a reason, CLI completes."""
    import label_stoplines as ls

    rows = [{"t": 0.0, "signs": [{"cls": "stop_sign", "x": math.nan, "y": 10.0}]}] + [{"t": float(k), "signs": []} for k in range(1, 30)]
    assert sl.flag_ego_approach(rows, _straight(30))[0]["signs"][0]["ego_approach"] is None
    assert sl.on_ego_track((math.nan, 10.0), [(0.0, 0.0), (0.0, 40.0)], 10.0, 2.0) is None
    for pos in ([math.nan, 0.0, 0.0], [math.inf, 0.0, 0.0], [0.0, 0.0, math.nan]):
        assert sl.ego_pose({"ego": {"pos": pos, "dir": [0.0, 1.0, 0.0]}}) is None, pos
        row = ls.label_row(PaintedLanes(_road()), {"t": 0, "ego": {"pos": pos, "dir": [0.0, 1.0, 0.0]}})
        assert row["bars"] == [] and row["skip_reason"] == "no_finite_pose", row
        json.dumps(row, allow_nan=False)
    from python.collect.static_signs import _project_world

    assert _project_world([{"cls": "stop_sign", "pos": [0.0, 5.0, 0.0]}], {"ego": {"pos": [math.nan, 0, 0], "dir": [0, 1, 0]}}) == []
    from cam_stamp_fixture import stamped

    good = stamped(_straight(4))
    good[2]["ego"]["pos"] = [math.nan, 4.0, 0.0]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in good), encoding="utf-8")
        (root / "d.json").write_text(json.dumps(_road() + [_line([(-2.5, 20.0), (2.5, 20.0)])]), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert ls.main([str(root), "--decals", str(root / "d.json"), "--roads", str(write_roads(root)), "--map", "synth", "--out", "s.jsonl"]) == 0
        out = [json.loads(x) for x in (root / "s.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(out) == 4 and out[2]["trainable"] is False and out[2]["untrainable_reason"] == "no_pose", out[2]
        assert out[0]["trainable"] is True and out[3]["trainable"] is True
        assert "untrainable:no_pose=1" in buf.getvalue(), buf.getvalue()
    print("  NaN sign -> None; NaN/inf pose -> no_finite_pose / no_pose, logged, CLI writes every row")


def _u_turn_states():
    """Past rows come south along x=0 (y 40 -> 2); at row k the car faces +y; then it drives east."""
    past = [(0.0, 40.0 - 2.0 * j) for j in range(20)]  # y 40..2
    k = len(past)
    now = [(0.0, 0.0)]
    east = [(2.0 * j, 0.0) for j in range(1, 30)]
    dirs = [[0.0, -1.0, 0.0]] * k + [[0.0, 1.0, 0.0]] + [[1.0, 0.0, 0.0]] * len(east)
    return [{"t": float(i), "ego": {"pos": [x, y, 0.0], "dir": dirs[i]}} for i, (x, y) in enumerate(past + now + east)], k


def check_past_track_is_not_the_approach() -> None:
    """Mutants A12/L4: the car's PAST track must not count as its approach."""
    import label_stoplines as ls

    states, k = _u_turn_states()
    paint = PaintedLanes([_line([(-2.5, 15.0), (2.5, 15.0)])])
    out = ls.flag_ego_lane([ls.label_row(paint, s) for s in states], states)
    b = _bar(out[k], 15.0)
    assert b["ego_lane"] is False, b
    rows = [{"t": s["t"], "signs": []} for s in states]
    rows[k] = {"t": states[k]["t"], "signs": [{"cls": "stop_sign", "x": 0.0, "y": 15.0}]}
    assert sl.flag_ego_approach(rows, states)[k]["signs"][0]["ego_approach"] is False
    print("  bar / sign on the past track only: ego_lane False, ego_approach False")


def check_dropped_pose_keeps_index() -> None:
    """Mutant A18: a no-pose row keeps its track slot; later rows' futures start at their own pose."""
    # Rows 0..5 drive +y; row 1 has no pose; from row 6 the car turns hard right (+x).
    pts = [(0.0, 2.0 * k) for k in range(6)] + [(2.0 * j, 10.0) for j in range(1, 20)]
    states = [{"t": float(i), "ego": {"pos": [x, y, 0.0], "dir": [0.0, 1.0, 0.0] if i < 6 else [1.0, 0.0, 0.0]}} for i, (x, y) in enumerate(pts)]
    states[1] = {"t": 1.0, "ego": {"pos": None}}
    k = 5  # at (0, 10) heading +y; a sign 1.58 m ahead-left is passed by the current pose only
    rows = [{"t": s["t"], "signs": []} for s in states]
    rows[k] = {"t": 5.0, "signs": [{"cls": "stop_sign", "x": -1.5, "y": 0.5}]}
    assert sl.flag_ego_approach(rows, states)[k]["signs"][0]["ego_approach"] is True
    print("  dropped pose row: the sign beside row 5's own pose is on its approach (no index shift)")


def check_track_tolerances_are_pinned() -> None:
    """Mutants A5/A7/L2: 2.0 m is on the track, 2.01 m is not (signs and bars)."""
    import label_stoplines as ls

    assert sl.APPROACH_TOL_M == 2.0 and ls.EGO_LANE_TRACK_TOL_M == 2.0
    # Track: the pose at the origin, then a lane at x = 2.0 m from y=2 on (so the target at (0, 20) is 2.0 m off it).
    def states(off):
        pts = [(0.0, 0.0)] + [(off, 2.0 * j) for j in range(1, 30)]
        return [{"t": float(i), "ego": {"pos": [x, y, 0.0], "dir": [0.0, 1.0, 0.0]}} for i, (x, y) in enumerate(pts)]

    for off, want in ((2.0, True), (2.01, False)):
        rows = [{"t": 0.0, "signs": [{"cls": "stop_sign", "x": 0.0, "y": 20.0}]}] + [{"t": float(i), "signs": []} for i in range(1, 30)]
        assert sl.flag_ego_approach(rows, states(off))[0]["signs"][0]["ego_approach"] is want, off
        b = _bar(_flag([_line([(-2.5, 20.0), (2.5, 20.0)])], states(off)), 20.0)
        assert b["ego_lane"] is want, (off, b)
    print("  track at 2.00 m: on the approach; 2.01 m: not (signs and bars)")


def check_only_solid_white_is_a_stop_bar() -> None:
    """P3-06 / r5 chaining: a dashed, yellow or reflector stroke across the road is a mask, never a stop bar."""
    car = ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert pl.STOP_BAR_MATERIALS == frozenset({"line_white", "m_line_white"})
    for mat in ("line_dashed_short", "line_dashed_short_yellow", "line_yellow", "line_reflectors", "line_dashed_long"):
        p = PaintedLanes(_road() + [_line([(-11.7, 26.3), (0.0, 26.5), (10.2, 26.7)], material=mat)])
        bars, masks = p.stop_lines_ahead(*car), p.masked_cross_paint(*car)
        assert bars == [] and len(masks) == 1 and masks[0]["valid"] is False, (mat, bars, masks)
        assert masks[0]["x0"] < -11.0 and masks[0]["x1"] > 10.0, masks  # the whole stroke, flagged no-loss
    p = PaintedLanes(_road() + [_line([(-11.7, 26.3), (0.0, 26.5), (10.2, 26.7)], material="m_line_white")])
    assert len(p.stop_lines_ahead(*car)) == 1 and p.masked_cross_paint(*car) == []
    print("  dashed / yellow / reflector strokes across the road: mask only; solid white: stop bar")


def check_sign_positions_say_what_they_are() -> None:
    """P3-09/P3-10: map-signal x/y is the approach's stop point, scenetree x/y is the sign object."""
    from python.collect.static_signs import _project_world

    raw = [{"action": 3.0, "instance": "stop 70", "pos": {"x": 0.0, "y": 19.5, "z": 0.0}, "state": "basicStop"},
           {"instance": "trafficLight 1", "pos": [1.0, 30.0, 0.0], "state": "red"}]
    rows = sl.labels_from_signals(raw, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert len(rows) == 2 and all(r["pos_kind"] == sl.POS_KIND_STOP_POINT == "stop_point" for r in rows), rows
    static = _project_world([{"cls": "stop_sign", "pos": [5.9, 16.9, 2.6]}], {"ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}})
    assert static and static[0]["pos_kind"] == sl.POS_KIND_SIGN_OBJECT, static
    print("  signal labels: pos_kind=stop_point; scenetree labels: pos_kind=sign_object")


def check_static_g3_boundary_is_pinned() -> None:
    """Skeptic r4 item 9 / F8b: a scenetree sign exactly SIGN_BEHIND_M (1.0 m) behind is kept, 1.05 m dropped."""
    from python.collect.static_signs import merge_static_into_rows

    state = {"t": 1.0, "tags": {"map": "west_coast_usa"}, "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}}
    catalog = {"src": "scenetree", "maps": {"west_coast_usa": {"matches": 2, "signs": [
        {"cls": "stop_sign", "pos": [10.0, -1.0, 0.0], "shapeName": "/art/shapes/objects/s_sign_stop.dae"},
        {"cls": "yield", "pos": [-10.0, -1.05, 0.0], "shapeName": "/art/shapes/objects/s_sign_yield.dae"},
    ]}}}
    rows = merge_static_into_rows([{"t": 1.0, "signs": []}], [state], catalog)
    got = [(s["cls"], round(float(s["y"]), 2)) for s in rows[0]["signs"]]
    assert got == [("stop_sign", -1.0)], rows
    print("  static G3: y=-1.00 kept, y=-1.05 dropped")


def check_deck_gate_uses_future_track_only() -> None:
    """Skeptic r4 item 8 / F4e: the 3-D gate reads the track height from row k on, never the past.

    The car first drove south UNDER the bar's plan point on a lower deck (z -2), looped, and now drives
    north on the bar's own road (z 0). The past pass must not make the bar 'another deck'."""
    import label_stoplines as ls

    south = [{"t": float(i), "ego": {"pos": [0.0, 40.0 - 2.0 * i, -2.0], "dir": [0.0, -1.0, 0.0]}} for i in range(30)]
    north = [{"t": float(30 + j), "ego": {"pos": [0.0, -16.0 + 2.0 * j, 0.0], "dir": [0.0, 1.0, 0.0]}} for j in range(40)]
    states = south + north
    k = 38
    assert states[k]["ego"]["pos"][1] == 0.0
    paint = PaintedLanes(_road(0.0) + [_line([(-2.5, 15.0), (2.5, 15.0)], z=0.0)])
    out = [ls.label_row(paint, st) if i == k else {"t": st["t"], "bars": []} for i, st in enumerate(states)]
    b = _bar(ls.flag_ego_lane(out, states, deck_dz_m=1.5)[k], 15.0)
    assert b["ego_lane"] is True, b
    print("  deck gate: an earlier pass under the bar (z -2) does not count; future track z 0 -> True")


def main() -> None:
    check_sign_positions_say_what_they_are()
    check_only_solid_white_is_a_stop_bar()
    check_other_deck_bar_is_not_ego_lane()
    check_multinode_stop_line_is_one_bar()
    check_right_to_left_two_node_bar()
    check_bar_z_is_its_own_decal()
    check_bar_z_match_radius()
    check_skew_boundary_is_pinned()
    check_teleport_is_not_driving()
    check_nan_inputs()
    check_past_track_is_not_the_approach()
    check_dropped_pose_keeps_index()
    check_track_tolerances_are_pinned()
    check_static_g3_boundary_is_pinned()
    check_deck_gate_uses_future_track_only()
    print("test_label_geometry_r5: OK")


if __name__ == "__main__":
    main()
