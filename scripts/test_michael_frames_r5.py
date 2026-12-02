#!/usr/bin/env python3
"""#297 r5 Michael frames f1-f6, Skeptic's numeric gate, measured in the WORLD frame against the painted decals.

Real data, trimmed: tests/fixtures/michael_frames_r5/frames.json holds each frame's recorded pose, every paint decal
within 130 m (west_coast_usa DecalRoad cache) and the map's signal stop points within 70 m. Bar angle, bar-to-paint
distance, inbound span, junction membership and bars-per-approach are map geometry: no camera time is involved, so
none of this needs cap_est (the rows of these clips stay untrainable; that is cam_pose's job, not tested here).
Public API only (PaintedLanes.stop_lines_ahead), so the same file runs on older heads for the fail-first record.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.debug.painted_lanes import PaintedLanes, _catmull_rom  # noqa: E402
import label_stoplines as ls  # noqa: E402  (scripts/, next to this file)

FIX = json.loads((ROOT / "tests" / "fixtures" / "michael_frames_r5" / "frames.json").read_text(encoding="utf-8"))
STOP_PAINT = {"line_white", "m_line_white"}
CENTRE = {"line_yellow", "m_line_yellow", "line_yellowblack", "line_dashed_short_yellow"}
PAINT_M = 0.3       # bar-to-paint distance along the approach
ANGLE_DEG = 5.0     # bar angle to its painted stroke
EDGE_M = 0.3        # bar end to the inbound lane edge (centre line / edge line)
APPROACH_M = 5.0    # a map stop point belongs to the bar within this (plan, to the bar segment)
STOP_ON_BAR_M = 1.0  # a traffic light's stop point lies on its inbound bar half


def _frame(tag: str):
    fr = FIX["frames"][tag]
    ids = list(fr["decals"])
    decals = [FIX["decals"][str(k)] for k in ids]
    paint = PaintedLanes(decals)
    p0 = np.asarray(fr["pos"][:2], dtype=float)
    f = np.asarray(fr["dir"][:2], dtype=float)
    f /= np.hypot(*f)
    r = np.asarray([f[1], -f[0]])
    return fr, ids, decals, paint, p0, f, r


def _bars(tag: str):
    fr, ids, decals, paint, p0, f, r = _frame(tag)
    return fr, ids, decals, paint.stop_lines_ahead(fr["pos"], fr["dir"]), p0, f, r


def _world(b: dict, p0, f, r) -> tuple[np.ndarray, np.ndarray]:
    return p0 + b["xa"] * r + b["ya"] * f, p0 + b["xb"] * r + b["yb"] * f


def _seg_dist(p, a, b) -> float:
    d = b - a
    L2 = float(d @ d)
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ d) / L2))
    return float(np.hypot(*(p - (a + d * t))))


def _poly_dist(p, poly) -> float:
    return min(_seg_dist(p, a, b) for a, b in zip(poly[:-1], poly[1:]))


def _painted_stroke(A, B, decals, ids):
    """The stop-paint decal under the bar: (decal id, perpendicular paint distance of the bar's ends and middle, angle)."""
    best = None
    u = (B - A) / max(np.hypot(*(B - A)), 1e-9)
    mid = 0.5 * (A + B)
    for k, d in zip(ids, decals):
        if str(d.get("material") or "").lower() not in STOP_PAINT:
            continue
        n = np.asarray([q[:2] for q in d["nodes"]], dtype=float)
        a, b = n[0], n[-1]
        L = float(np.hypot(*(b - a)))
        if L < 1e-6 or _seg_dist(mid, a, b) > 2.0:
            continue
        w = (b - a) / L
        nn = np.asarray([-w[1], w[0]])
        perp = max(abs(float((q - a) @ nn)) for q in (A, B, mid))
        ang = math.degrees(math.acos(min(1.0, abs(float(u @ w)))))
        if best is None or perp < best[1]:
            best = (k, perp, ang)
    return best


def _lane_polys(decals, ids, materials=None):
    out = {}
    for k, d in zip(ids, decals):
        m = str(d.get("material") or "").lower()
        if materials is not None and m not in materials:
            continue
        out[k] = _catmull_rom(d["nodes"])[:, :2]
    return out


def _stops_in_view(fr, p0, f, r):
    out = []
    for s in fr["signals"]:
        d = np.asarray(s["pos"][:2]) - p0
        x, y = float(d @ r), float(d @ f)
        if -1.0 <= y <= 80.0 and abs(x) <= 40.0 and abs(s["pos"][2] - fr["pos"][2]) <= 3.0:
            out.append((s["instance"], np.asarray(s["pos"][:2])))
    return out


def _gate(tag: str, bars, decals, ids, p0, f, r) -> list[tuple]:
    """Per bar: (decal, paint_m, angle_deg) - the painted stroke it lies on."""
    rows = []
    for b in bars:
        A, B = _world(b, p0, f, r)
        st = _painted_stroke(A, B, decals, ids)
        assert st is not None, (tag, "bar on no stop paint", b)
        rows.append(st)
        assert st[1] <= PAINT_M, (tag, f"bar {st[1]:.2f} m off its paint (decal {st[0]})", b)
        assert st[2] <= ANGLE_DEG, (tag, f"bar {st[2]:.1f} deg off its paint (decal {st[0]})", b)
    return rows


def _labeler(tag: str) -> dict:
    """The real labeler (scripts/label_stoplines.label_row) on the frame's recorded pose and its decals."""
    fr, ids, decals, paint, p0, f, r = _frame(tag)
    return ls.label_row(paint, {"t": 0.0, "map": "west_coast_usa", "ego": {"pos": fr["pos"], "dir": fr["dir"]}})


def check_f1_highway_lines_are_not_bars() -> None:
    """f1 clip003 f204: the curving highway's lane lines crossing the view at 53-71 m (decals 3947 dashed, 4026
    centre, 5681 edge, 4177 dashed, 4270 edge) are never STOP BARS in the labeler's output. Only src=stop_line rows
    count: a mask row (src=mask) is no bar and is not credit for a pass. Any stop bar in the frame must sit at a map
    stop point, and none may lie in the 52-72 m band the audit flagged. (This frame has map stop points at 37-55 m
    on three side roads, so bars at those are correct; see michael_frames_gate.md for the 'no junction' conflict.)"""
    fr, ids, decals, _bars_unused, p0, f, r = _bars("f1")
    out = _labeler("f1")
    bars = [b for b in out["bars"] if b.get("src") == "stop_line"]
    masks = out.get("masks", [])
    assert all(m.get("src") != "stop_line" for m in masks), masks
    flagged = {3947, 4026, 5681, 4177, 4270}
    stops = _stops_in_view(fr, p0, f, r)
    for b in bars:
        A, B = _world(b, p0, f, r)
        st = _painted_stroke(A, B, decals, ids)
        assert st is None or st[0] not in flagged, ("f1 highway line as bar", st, b)
        assert not (52.0 <= b["y_m"] <= 72.0), ("f1 bar in the 53-71 m dash band", b)
        assert any(_seg_dist(s, A, B) <= APPROACH_M for _, s in stops), ("f1 bar not at a map stop point", b)
    _gate("f1", bars, decals, ids, p0, f, r)
    print(f"  f1: labeler emits {len(bars)} stop bar(s), 0 on the 53-71 m highway lines, each at a map stop point ({[n for n, _ in stops]}); {len(masks)} mask row(s) not counted")


def check_f2_one_bar_per_approach_on_paint_inbound_only() -> None:
    """f2 clip015 f195: one bar per stop approach (stop 69/70/71), none from the dashed junction strokes (26.7 / 37.0 m),
    the ego bar on its paint with its ends on the inbound lane edges (yellow centre / right edge), never past the centre."""
    fr, ids, decals, bars, p0, f, r = _bars("f2")
    stops = _stops_in_view(fr, p0, f, r)
    assert len(stops) == 3, stops
    for name, s in stops:
        near = [b for b in bars if _seg_dist(s, *_world(b, p0, f, r)) <= APPROACH_M]
        assert len(near) == 1, ("f2 bars at approach", name, len(near), bars)
    assert len(bars) == len(stops), ("f2 extra bars", [round(b["y_m"], 1) for b in bars])
    rows = _gate("f2", bars, decals, ids, p0, f, r)
    assert all(str(FIX["decals"][str(k)]["material"]).lower() in STOP_PAINT for k, _, _ in rows)
    ego = [b for b in bars if b["xa"] <= 0.0 <= b["xb"]]
    assert len(ego) == 1, ego
    A, B = _world(ego[0], p0, f, r)
    edges = _lane_polys(decals, ids)
    edges = {k: v for k, v in edges.items() if k != 4678}
    da = min(_poly_dist(A, v) for v in edges.values())
    db = min(_poly_dist(B, v) for v in edges.values())
    assert da <= EDGE_M and db <= EDGE_M, ("f2 ego bar ends off the lane edges", da, db)
    _not_past_centre("f2", A, B, decals, ids)
    print(f"  f2: 3 approaches -> 3 bars; ego bar ends {da:.2f}/{db:.2f} m from the lane edges; no bar from the dashed strokes")


def _not_past_centre(tag, A, B, decals, ids) -> None:
    """0 m into the opposing lanes: no centre line crosses the bar's interior (more than EDGE_M in from its ends)."""
    L = float(np.hypot(*(B - A)))
    u = (B - A) / L
    n = np.asarray([-u[1], u[0]])
    for k, poly in _lane_polys(decals, ids, CENTRE).items():
        for p, q in zip(poly[:-1], poly[1:]):
            dp, dq = float((p - A) @ n), float((q - A) @ n)
            if dp * dq > 0 or abs(dp - dq) < 1e-12:
                continue
            x = p + (q - p) * (dp / (dp - dq))
            s = float((x - A) @ u)
            assert not (EDGE_M < s < L - EDGE_M), (tag, f"centre line {k} crosses the bar at {s:.2f} of {L:.2f} m")


def _box(decals, ids, box_ids):
    pts = np.vstack([np.asarray([q[:2] for q in FIX["decals"][str(k)]["nodes"]]) for k in box_ids])
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    return pts[order]


def _inside(p, poly) -> bool:
    x, y, inside = float(p[0]), float(p[1]), False
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _check_box_junction(tag: str) -> None:
    fr, ids, decals, bars, p0, f, r = _bars(tag)
    lights = [(n, s) for n, s in _stops_in_view(fr, p0, f, r) if n.startswith("trafficLight")]
    assert len(lights) == 4, lights
    for name, s in lights:
        near = [b for b in bars if _seg_dist(s, *_world(b, p0, f, r)) <= APPROACH_M]
        assert len(near) == 1, (tag, "bars at approach", name, len(near), [round(b["y_m"], 1) for b in bars])
        # inbound half: a light's stop point is on its own approach's bar (0.15-0.2 m on this junction)
        assert _seg_dist(s, *_world(near[0], p0, f, r)) <= STOP_ON_BAR_M, (tag, "light stop point off its bar (opposing half?)", name)
    box = _box(decals, ids, (5670, 6188, 5745, 4677))
    for b in bars:
        A, B = _world(b, p0, f, r)
        assert not _inside(0.5 * (A + B), box), (tag, "bar inside the junction box", b)
        # each approach's travel direction points into the junction (flag_ego_lane uses it: leaving the box over
        # another approach's bar is not stopping at it)
        tv = b.get("travel")
        assert tv is not None, (tag, "approach bar without a travel direction", b)
        tw = tv[0] * r + tv[1] * f
        assert float(tw @ (box.mean(axis=0) - 0.5 * (A + B))) > 0.0, (tag, "travel points out of the junction", b)
    rows = _gate(tag, bars, decals, ids, p0, f, r)
    got = {k for k, _, _ in rows}
    assert not got & {5670, 6188, 5745, 4677, 6219}, (tag, "box edge / lane line as bar", got)
    for b in bars:
        A, B = _world(b, p0, f, r)
        _not_past_centre(tag, A, B, decals, ids)
    ego = [b for b, (k, _, _) in zip(bars, rows) if k == 5883]
    A, B = _world(ego[0], p0, f, r)
    dc = min(min(_poly_dist(A, v), _poly_dist(B, v)) for v in _lane_polys(decals, ids, CENTRE).values())
    assert dc <= EDGE_M, (tag, "ego bar not cut at the centre line", dc)
    paint = PaintedLanes(decals)
    for m in paint.masked_cross_paint(fr["pos"], fr["dir"]):
        assert all(abs(m["y_m"] - b["y_m"]) > PAINT_M or not (b["xa"] <= 0.0 <= b["xb"]) for b in bars), (tag, "a labelled bar is also a mask", m)
    print(f"  {tag}: 4 light approaches -> 4 bars on paint ({sorted(got)}), none in the box, ego bar cut at the centre ({dc:.2f} m)")


def check_f3_box_junction_four_approaches() -> None:
    """f3 clip000 f10 (standing): bars perpendicular to each approach = on the painted stroke; one per light approach
    (left and top included); the box edge at 20.2 m and the lane line at 27.8 m are not bars."""
    _check_box_junction("f3")


def check_f6_box_junction_stopped_control() -> None:
    """f6 clip000 f12 (v=0, same junction): the 20.2 m box edge goes, 14.9 / 27.x m bars follow the paint angle."""
    _check_box_junction("f6")


def check_f4_bar_follows_skewed_paint() -> None:
    """f4 clip028 f200 (28 deg skewed junction): the bar at the light approaches lies on its painted stroke within 5 deg."""
    fr, ids, decals, bars, p0, f, r = _bars("f4")
    lights = [s for n, s in _stops_in_view(fr, p0, f, r) if n.startswith("trafficLight")]
    near = [b for b in bars if any(_seg_dist(s, *_world(b, p0, f, r)) <= APPROACH_M for s in lights)]
    assert near, ("f4 no bar at the light approaches", bars)
    rows = _gate("f4", near, decals, ids, p0, f, r)
    print(f"  f4: bar(s) at the lights on paint: " + ", ".join(f"decal {k} {p:.2f} m / {a:.1f} deg" for k, p, a in rows))


def check_f5_box_exit_bar_on_paint() -> None:
    """f5 clip000 f238 (turning out of a box junction): the 21 deg box edge (y 1.5) is not a bar; the bar ahead lies on
    the paint (decal 4238), inbound half only (cut at the yellow centre)."""
    fr, ids, decals, bars, p0, f, r = _bars("f5")
    rows = _gate("f5", bars, decals, ids, p0, f, r)
    got = [k for k, _, _ in rows]
    assert 5083 not in got and 4238 in got, got
    box = _box(decals, ids, (5083, 6145, 6173, 4255))
    for b in bars:
        A, B = _world(b, p0, f, r)
        assert not _inside(0.5 * (A + B), box), ("f5 bar inside the junction box", b)
        _not_past_centre("f5", A, B, decals, ids)
    stops = _stops_in_view(fr, p0, f, r)
    for name, s in stops:  # stop 32: the right approach, its bar runs beside the car (y -7.0..3.8)
        near = [q for q in bars if _seg_dist(s, *_world(q, p0, f, r)) <= APPROACH_M]
        assert len(near) == 1, ("f5 bars at approach", name, len(near))
    b = bars[got.index(4238)]
    A, B = _world(b, p0, f, r)
    dc = min(min(_poly_dist(A, v), _poly_dist(B, v)) for v in _lane_polys(decals, ids, CENTRE).values())
    assert dc <= EDGE_M, ("f5 bar not cut at the centre", dc)
    # the car drives out on the right half (x > -4.4, the yellow centre 6580 ends at (-4.4, 3.4)): inbound = left half
    assert max(b["xa"], b["xb"]) <= -4.4 + EDGE_M, ("f5 bar 4238 keeps the outbound half", b)
    print(f"  f5: box edge 5083 not a bar; bar ahead = decal 4238 on paint, cut at the centre ({dc:.2f} m); {len(bars)} bar(s)")


def check_stroke_inside_a_box_is_not_a_bar() -> None:
    """Junction-box guard: a stop-paint stroke inside a closed box of 4 white strokes is mid-junction, never a bar,
    even with a lane line ending on it; the same stroke outside the box is a bar."""
    def line(pts, mat="line_white"):
        return {"material": mat, "nodes": [[x, y, 0.0, 0.2] for x, y in pts]}
    box = [line([(-6, 10), (6, 10)]), line([(6, 10), (6, 22)]), line([(6, 22), (-6, 22)]), line([(-6, 22), (-6, 10)])]
    road = [line([(x, -40.0), (x, 0.0), (x, 8.0)], "line_dashed_short") for x in (-3.0, 0.0, 3.0)]
    inside = [line([(-4.0, 16.0), (4.0, 16.0)]), line([(0.0, 16.0), (0.0, 19.0), (0.0, 21.0), (0.0, 40.0), (0.0, 60.0)], "line_dashed_long")]
    outside = [line([(-5.0, 8.0), (5.0, 8.0)])]
    bars = PaintedLanes(box + road + inside).stop_lines_ahead([0.0, -20.0, 0.0], [0.0, 1.0, 0.0])
    assert not [b for b in bars if abs(b["y_m"] - 36.0) < 0.5], ("stroke inside the box labelled", bars)
    bars = PaintedLanes(box + road + outside).stop_lines_ahead([0.0, -20.0, 0.0], [0.0, 1.0, 0.0])
    assert [b for b in bars if abs(b["y_m"] - 28.0) < 0.3], ("stroke outside the box lost", bars)
    print("  box guard: stroke inside the box -> no bar; outside -> bar")


def check_touch_evidence_boundary() -> None:
    """BAR_TOUCH_M: a lane line ending 0.99 m from a 30 deg skewed stroke makes it an approach bar; 1.01 m does not
    (and the legacy x=0 rule masks a 30 deg stroke)."""
    c, s_ = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    stroke = {"material": "line_white", "nodes": [[-4 * c, 20 - 4 * s_, 0.0, 0.2], [4 * c, 20 + 4 * s_, 0.0, 0.2]]}
    n = (-s_, c)
    for d, want in ((0.99, 1), (1.01, 0)):
        lane = {"material": "line_dashed_short", "nodes": [[-(d + 30) * n[0], 20 - (d + 30) * n[1], 0.0, 0.2], [-d * n[0], 20 - d * n[1], 0.0, 0.2]]}
        bars = PaintedLanes([stroke, lane]).stop_lines_ahead([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert len(bars) == want, (d, bars)
    print("  touch evidence: lane line ending 0.99 m from a 30 deg stroke -> bar; 1.01 m -> none")


def check_crossing_bar_counts_from_its_crossing() -> None:
    """A bar across the car's line is labelled while its x=0 crossing is in the legacy window (y >= -1 m): a 30 deg
    bar with lane evidence crossing at y=-0.5 is kept, at y=-1.5 (car past it) it is not, though its far end is ahead."""
    c, s_ = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    n = (-s_, c)
    for y0, want in ((-0.5, 1), (-1.5, 0)):
        stroke = {"material": "line_white", "nodes": [[-4 * c, y0 - 4 * s_, 0.0, 0.2], [4 * c, y0 + 4 * s_, 0.0, 0.2]]}
        lane = {"material": "line_dashed_short", "nodes": [[-30.5 * n[0], y0 - 30.5 * n[1], 0.0, 0.2], [-0.5 * n[0], y0 - 0.5 * n[1], 0.0, 0.2]]}
        bars = PaintedLanes([stroke, lane]).stop_lines_ahead([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert len(bars) == want, (y0, bars)
    print("  crossing window: 30 deg bar crossing x=0 at -0.5 m -> bar; at -1.5 m (car past it) -> none")


def check_world_bar_ego_lane_by_approach_travel() -> None:
    """flag_ego_lane on world-frame approach bars: the ego's bar is one the car's later track drives over in the
    approach's travel direction (into the junction) AND that spans the car (y_m is then the distance along the
    heading). Driving out of a junction over another approach's bar is False (clip000 f15: the car crosses the
    right approach's bar 4705 leaving the box, at 86 deg); driven over but not spanning the car -> False."""
    state = [{"ego": {"pos": [0.0, 2.0 * i, 0.0], "dir": [0.0, 1.0, 0.0]}} for i in range(31)]
    def bar(y, x0, x1, travel):
        return {"src": "stop_line", "valid": True, "y_m": y, "x0": x0, "x1": x1, "xa": x0, "ya": y, "xb": x1, "yb": y,
                "z": 0.0, "evidence": "lane_line", "crosses_ego": x0 <= 0.0 <= x1, "travel": travel}
    rows = [{"bars": [bar(10.0, -3.0, 3.0, [0.0, 1.0]), bar(30.0, -3.0, 3.0, [0.0, -1.0]), bar(20.0, -0.5, 4.0, [0.0, 1.0])]}]
    out = ls.flag_ego_lane(rows, state)
    got = [b["ego_lane"] for b in out[0]["bars"]]
    assert got == [True, False, False], got
    print("  ego_lane: approach bar driven over into the junction -> True; exited over -> False; not spanning the car -> False")


def main() -> int:
    check_world_bar_ego_lane_by_approach_travel()
    check_touch_evidence_boundary()
    check_crossing_bar_counts_from_its_crossing()
    check_stroke_inside_a_box_is_not_a_bar()
    check_f1_highway_lines_are_not_bars()
    check_f2_one_bar_per_approach_on_paint_inbound_only()
    check_f3_box_junction_four_approaches()
    check_f6_box_junction_stopped_control()
    check_f4_bar_follows_skewed_paint()
    check_f5_box_exit_bar_on_paint()
    print("test_michael_frames_r5: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
