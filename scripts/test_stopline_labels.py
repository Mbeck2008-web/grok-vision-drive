#!/usr/bin/env python3
"""Stop-line labels are separate from lane_gt. No planner, no viz, no GPU."""
from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from synth_roads_fixture import write_roads  # noqa: E402  (the CLI fails closed without lane ribbons)
from cam_stamp_fixture import stamped  # noqa: E402  (#297 Fix 1a: camera pose == row pose)

from python.debug.painted_lanes import HEADING_MAX_DEG, LOOKAHEADS_M, PaintedLanes  # noqa: E402

CAR = ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
HALF = 1.75


def _line(pts, material: str = "line_white") -> dict:
    return {"material": material, "nodes": [[float(x), float(y), 0.0, 0.15] for x, y in pts]}


def _through_road() -> list[dict]:
    ys = list(np.arange(-10.0, 40.1, 2.0))
    return [
        _line([(-HALF, y) for y in ys]),
        _line([(HALF, y) for y in ys]),
    ]


def check_isolation() -> None:
    banned = ("label_stoplines", "stopline")
    targets = [
        ROOT / "python" / "run_vision.py",
        ROOT / "python" / "control" / "actuate.py",
        ROOT / "python" / "planning" / "path_predictor.py",
    ]
    targets.extend(sorted((ROOT / "python" / "perception").glob("*.py")))
    targets.extend(sorted((ROOT / "python" / "viz").glob("*.py")))
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [alias.name for alias in node.names]
            for name in names:
                low = name.lower()
                assert "label_stoplines" not in low, f"{path.name} imports {name}"
                if path.parent.name in {"planning", "control", "perception", "viz"}:
                    assert "stopline" not in low, f"{path.name} imports {name}"
    print(f"  isolation: {len(targets)} runtime files do not import the stopline writer")


def check_heading_roles() -> None:
    from python.debug.painted_lanes import paint_heading_role

    assert paint_heading_role(0.0) == "lane"
    assert paint_heading_role(HEADING_MAX_DEG) == "lane"
    assert paint_heading_role(50.0) == "mask"
    assert paint_heading_role(60.0) == "stop_line"
    assert paint_heading_role(90.0) == "stop_line"
    print("  heading roles: <=45 lane, 45-60 mask, >=60 stop_line")


def check_through_road_lane_gt_unchanged() -> None:
    paint = PaintedLanes(_through_road())
    lanes = paint.lane_at(*CAR)
    assert len(lanes) == len(LOOKAHEADS_M)
    for y, got in zip(LOOKAHEADS_M, lanes):
        assert got is not None, (y, lanes)
        assert abs(got[0] + HALF) < 0.1 and abs(got[1] - HALF) < 0.1, (y, got)
    bars = paint.stop_lines_ahead(*CAR)
    assert bars == [], bars
    print("  through-road: lane_at unchanged, no stop_line")


def check_stop_bar_is_labelled_not_a_lane() -> None:
    decals = _through_road() + [_line([(-2.0, 15.0), (2.0, 15.0)])]
    paint = PaintedLanes(decals)
    lanes = paint.lane_at(*CAR)
    for y, got in zip(LOOKAHEADS_M, lanes):
        assert got is not None, (y, lanes)
        assert abs(got[0] + HALF) < 0.1 and abs(got[1] - HALF) < 0.1, (y, got)
    bars = paint.stop_lines_ahead(*CAR)
    assert len(bars) == 1, bars
    bar = bars[0]
    assert bar["src"] == "stop_line"
    assert abs(float(bar["y_m"]) - 15.0) < 0.3, bar
    assert bar.get("valid") is True
    print("  stop bar at y=15 is src=stop_line and is not scored as a lane")


def check_diagonal_guide_is_masked() -> None:
    # ~50 deg off +y: dy, dx such that angle from heading is 50 deg
    ang = math.radians(50.0)
    # segment direction (sin 50, cos 50) relative to +y? heading +y=(0,1),
    # a direction at 50 deg is (sin 50, cos 50)
    dx, dy = math.sin(ang), math.cos(ang)
    decals = _through_road() + [_line([(dx * t, 20.0 + dy * t) for t in (-3.0, 3.0)])]
    paint = PaintedLanes(decals)
    lanes = paint.lane_at(*CAR)
    assert lanes[0] is not None
    bars = paint.stop_lines_ahead(*CAR)
    assert bars == [], bars
    masked = paint.masked_cross_paint(*CAR)
    assert masked, masked
    assert all(row["src"] == "mask" for row in masked), masked
    print("  ~50 deg crossing paint is mask, not a lane and not a stop_line")


def _left_curve(radius: float, ang1: float, n: int = 25, ang0: float = -0.3) -> list[dict]:
    """Left-hand painted lane: centerline radius ``radius``, arc to ``ang1`` rad."""
    def arc(r: float) -> dict:
        pts = [
            ((-radius + r * math.cos(ang)), r * math.sin(ang))
            for ang in np.linspace(ang0, ang1, n)
        ]
        return _line(pts)
    return [arc(radius - HALF), arc(radius + HALF)]


def _corner_90(radius: float = 8.0, straight_end: float = 15.0, n_arc: int = 20) -> list[dict]:
    """Straight painted lane, then a 90° left corner of the given radius."""
    ys = list(np.arange(-10.0, straight_end + 0.01, 2.0))

    def side(xoff: float, r_side: float) -> dict:
        pts = [(xoff, y) for y in ys]
        cx, cy = -radius, straight_end
        for ang in np.linspace(0.0, math.pi / 2, n_arc)[1:]:
            pts.append((cx + r_side * math.cos(ang), cy + r_side * math.sin(ang)))
        return _line(pts)

    return [side(-HALF, radius - HALF), side(HALF, radius + HALF)]


# lane_at hex recorded from origin/main 72b5854 and rechecked on 73790a1
# (painted_lanes.lane_at is unchanged on those tips). CI checkouts are
# shallow and cannot git-show those SHAs.
_MAIN_LANE_AT_HEX = {
    "r=20 m arc to 1.5 rad": [
        ("-0x1.39734df99203ap+1", "0x1.2aa419a31d997p+0"),
        ("-0x1.2ef7e3f648440p+2", "-0x1.5f5df0b06b6fap-1"),
        None,
        None,
    ],
    "r=12 m through ~100 deg": [
        ("-0x1.86b040be6519dp+1", "0x1.9d9f3972fedf0p-1"),
        None,
        None,
        None,
    ],
    "90 deg 8 m corner": [
        ("-0x1.c000000000000p+0", "0x1.c000000000000p+0"),
        ("-0x1.c000000000000p+0", "0x1.c000000000000p+0"),
        None,
        None,
    ],
}


def _lane_at_hex(lanes) -> list:
    out = []
    for item in lanes:
        if item is None:
            out.append(None)
        else:
            out.append(tuple(float(x).hex() for x in item))
    return out


def check_tight_curves_and_corner_are_not_stop_lines() -> None:
    cases = [
        ("r=20 m arc to 1.5 rad", _left_curve(20.0, 1.5)),
        ("r=12 m through ~100 deg", _left_curve(12.0, math.radians(100.0))),
        ("90 deg 8 m corner", _corner_90()),
    ]
    for name, decals in cases:
        bars = PaintedLanes(decals).stop_lines_ahead(*CAR)
        assert bars == [], (name, bars)
        got = _lane_at_hex(PaintedLanes(decals).lane_at(*CAR))
        assert got == _MAIN_LANE_AT_HEX[name], (name, got, _MAIN_LANE_AT_HEX[name])
        print(f"  {name}: no stop_line, lane_at matches main bit-for-bit")


def check_writer_refuses_gt_jsonl() -> None:
    import io
    from contextlib import redirect_stdout
    import label_stoplines as ls

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text("{}\n", encoding="utf-8")
        decals = _through_road() + [_line([(-2.0, 15.0), (2.0, 15.0)])]
        decal_path = root / "decals.json"
        decal_path.write_text(json.dumps(decals), encoding="utf-8")

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = ls.main([str(root), "--decals", str(decal_path), "--out", "gt.jsonl"])
        text = buf.getvalue()
        assert code == 2, (code, text)
        assert not (root / "gt.jsonl").exists(), "writer must not create gt.jsonl"
        assert "refusing to overwrite" in text, text
        assert "--decals is required" not in text, text

        keep = b"KEEPME\n"
        existing = root / "gt.jsonl"
        existing.write_bytes(keep)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = ls.main([str(root), "--decals", str(decal_path), "--out", "gt.jsonl"])
        text = buf.getvalue()
        assert code == 2, (code, text)
        assert existing.read_bytes() == keep
        assert "refusing to overwrite" in text, text
        assert "--decals is required" not in text, text
    print("  writer refuses to overwrite gt.jsonl (with --decals; bytes unchanged)")


def check_cli_sidecar() -> None:
    import label_stoplines as ls

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        state = root / "state.jsonl"
        # One synthetic pose. The CLI labels from --decals JSON, not a level zip.
        state.write_text(
            json.dumps(stamped({"t": 1.0, "map": "synth", "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]})) + "\n",
            encoding="utf-8",
        )
        decals = _through_road() + [_line([(-2.0, 15.0), (2.0, 15.0)])]
        decal_path = root / "decals.json"
        decal_path.write_text(json.dumps(decals), encoding="utf-8")
        out = root / "stoplines.jsonl"
        code = ls.main([str(root), "--decals", str(decal_path), "--roads", str(write_roads(root)), "--out", out.name])
        assert code == 0, code
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows and rows[0]["t"] == 1.0
        found = [b for b in rows[0]["bars"] if b["src"] == "stop_line"]
        assert found and abs(float(found[0]["y_m"]) - 15.0) < 0.3, rows
        assert not out.with_name("gt.jsonl").exists()
    print("  CLI writes stoplines.jsonl beside state and leaves gt.jsonl alone")


def check_cli_reads_recorder_pose() -> None:
    """S2: recorder rows keep the pose under "ego"; the CLI must label them, not write empty bars."""
    import label_stoplines as ls

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = [
            {"t": 1.0 + 0.1 * k, "map": "synth", "ego": {"pos": [0.0, float(k), 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 10.0}}
            for k in range(3)
        ]
        (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stamped(rows)), encoding="utf-8")
        decal_path = root / "decals.json"
        decal_path.write_text(json.dumps(_through_road() + [_line([(-2.0, 15.0), (2.0, 15.0)])]), encoding="utf-8")
        code = ls.main([str(root), "--decals", str(decal_path), "--roads", str(write_roads(root)), "--out", "stoplines.jsonl"])
        assert code == 0, code
        out = [json.loads(line) for line in (root / "stoplines.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(out) == 3, out
        for k, row in enumerate(out):
            found = [b for b in row["bars"] if b["src"] == "stop_line"]
            assert found and abs(float(found[0]["y_m"]) - (15.0 - k)) < 0.3, (k, row)
    print("  CLI reads the recorder's ego-nested pose: a bar on every row")


def check_slanted_stroke_is_not_a_flat_stop_bar() -> None:
    """Fix 2: a 27 deg-slanted stroke (curved/diagonal junction guide) is not flattened into a stop bar.

    It is diverted to the mask list (no loss); a perpendicular bar carries its own endpoints and slope,
    so y anywhere along it is exact, and its y at x=0 sits on the stroke within 0.3 m.
    """
    skew = math.radians(27.0)
    dx, dy = math.cos(skew), math.sin(skew)          # 27 deg off perpendicular to the +y heading
    slanted = _line([(-6.0 * dx, 10.0 - 6.0 * dy), (6.0 * dx, 10.0 + 6.0 * dy)])
    paint = PaintedLanes(_through_road() + [slanted, _line([(-2.0, 20.0), (2.0, 20.2)])])
    bars = paint.stop_lines_ahead(*CAR)
    assert [round(b["y_m"], 1) for b in bars] == [20.1], bars
    bar = bars[0]
    for key in ("xa", "ya", "xb", "yb", "slope", "skew_deg"):
        assert key in bar, (key, bar)
    assert abs(bar["ya"] - 20.0) < 1e-6 and abs(bar["yb"] - 20.2) < 1e-6 and abs(bar["slope"] - 0.05) < 1e-6, bar
    masks = paint.masked_cross_paint(*CAR)
    hit = [m for m in masks if abs(m["y_m"] - 10.0) < 0.3]
    assert hit and all(m["valid"] is False and m["src"] == "mask" for m in hit), masks
    print("  27 deg stroke -> mask, not a stop bar; stop bar carries endpoints + slope")


def check_close_strokes_are_not_averaged() -> None:
    """Fix 2: two stop strokes 0.4 m apart stay two bars, each on its own paint (no 0.5 m averaging)."""
    paint = PaintedLanes(_through_road() + [_line([(-2.0, 10.0), (2.0, 10.0)]), _line([(-2.0, 10.4), (2.0, 10.4)])])
    ys = sorted(round(b["y_m"], 2) for b in paint.stop_lines_ahead(*CAR))
    assert ys == [10.0, 10.4], ys
    print("  strokes at 10.0 and 10.4 m stay two bars")


def check_bars_carry_z() -> None:
    """Fix 13: a bar carries the decal height where it crosses x=0 (world z, and dz to the car)."""
    bar_decal = {"material": "line_white", "nodes": [[-2.0, 15.0, 1.5, 0.15], [2.0, 15.0, 1.5, 0.15]]}
    bars = PaintedLanes(_through_road() + [bar_decal]).stop_lines_ahead((0.0, 0.0, 0.5), (0.0, 1.0, 0.0))
    assert len(bars) == 1 and abs(bars[0]["z"] - 1.5) < 1e-6 and abs(bars[0]["dz"] - 1.0) < 1e-6, bars
    # Stacked decks: the same plan bar painted at z=0 and z=5; a car at z=4.5 gets the deck it is on.
    low = {"material": "line_white", "nodes": [[-2.0, 15.0, 0.0, 0.15], [2.0, 15.0, 0.0, 0.15]]}
    high = {"material": "line_white", "nodes": [[-2.0, 15.0, 5.0, 0.15], [2.0, 15.0, 5.0, 0.15]]}
    for order in ([low, high], [high, low]):
        got = PaintedLanes(_through_road() + order).stop_lines_ahead((0.0, 0.0, 4.5), (0.0, 1.0, 0.0), z_max_m=None)
        assert got and all(abs(b["z"] - 5.0) < 1e-6 for b in got), got
    print("  bar z=1.5 (dz=+1.0 to the car); stacked bar takes the car's deck height")


def check_masks_are_split_from_bars() -> None:
    """Fix 14: mask rows ship in their own list; ``bars`` holds stop lines only."""
    import label_stoplines as ls

    ang = math.radians(50.0)
    guide = _line([(math.sin(ang) * t, 25.0 + math.cos(ang) * t) for t in (-3.0, 3.0)])
    paint = PaintedLanes(_through_road() + [_line([(-2.0, 15.0), (2.0, 15.0)]), guide])
    row = ls.label_row(paint, {"t": 1.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]})
    assert [b["src"] for b in row["bars"]] == ["stop_line"], row
    assert row["masks"] and all(m["src"] == "mask" and m["valid"] is False for m in row["masks"]), row
    print("  bars = stop lines only; masks in their own list")


def check_ego_lane_flag() -> None:
    """Fix 4: a cross-street bar and a bar the car never drives over are not the ego's stop line.

    ego_lane is True only when the bar spans the car's width at x=0 and the car's own later track
    passes over it; False when the track turns away or the bar does not span the car; None when
    the recording ends before the bar.
    """
    import label_stoplines as ls

    decals = _through_road() + [
        _line([(-2.0, 15.0), (2.0, 15.0)]),     # ego approach stop bar
        _line([(-7.0, 30.0), (0.5, 30.0)]),     # opposing-approach bar: ends just past x=0
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = [{"t": 1.0 + k, "map": "synth", "ego": {"pos": [0.0, 2.0 * k, 0.0], "dir": [0.0, 1.0, 0.0]}} for k in range(20)]
        (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stamped(rows)), encoding="utf-8")
        (root / "decals.json").write_text(json.dumps(decals), encoding="utf-8")
        assert ls.main([str(root), "--decals", str(root / "decals.json"), "--roads", str(write_roads(root)), "--out", "s.jsonl"]) == 0
        out = [json.loads(x) for x in (root / "s.jsonl").read_text(encoding="utf-8").splitlines()]
        first = {round(b["y_m"]): b for b in out[0]["bars"]}
        assert first[15]["ego_lane"] is True, first
        assert first[30]["ego_lane"] is False, first
        # turn right at y=10: the car never drives over the 15 m bar
        root2 = root / "turn"
        root2.mkdir()
        turn = [{"t": 1.0 + k, "map": "synth", "ego": {"pos": [0.0, 2.0 * k, 0.0] if k <= 5 else [2.0 * (k - 5), 10.0, 0.0],
                 "dir": [0.0, 1.0, 0.0] if k <= 5 else [1.0, 0.0, 0.0]}} for k in range(20)]
        (root2 / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stamped(turn)), encoding="utf-8")
        assert ls.main([str(root2), "--decals", str(root / "decals.json"), "--roads", str(write_roads(root)), "--out", "s.jsonl"]) == 0
        out2 = [json.loads(x) for x in (root2 / "s.jsonl").read_text(encoding="utf-8").splitlines()]
        b15 = next(b for b in out2[0]["bars"] if round(b["y_m"]) == 15)
        assert b15["ego_lane"] is False, out2[0]
    from python.train.intersection_labels import stop_line_target
    vals, mask = stop_line_target([{"src": "stop_line", "valid": True, "y_m": 8.0, "ego_lane": False},
                                   {"src": "stop_line", "valid": True, "y_m": 15.0, "ego_lane": True}])
    assert float(vals[0]) == 15.0 and float(mask[0]) == 1.0, (vals, mask)
    print("  ego_lane: approach bar True, opposing / turned-away bar False; trainer skips False")


def check_crosswalk_paint_is_documented_unlabelled() -> None:
    """Fix 7: crosswalk decals are not lane/stop paint; the module doc says so (no silent gap)."""
    import python.debug.painted_lanes as pl

    zebra = {"material": "crossing_white", "nodes": [[-3.0, 12.0, 0.0, 3.0], [3.0, 12.0, 0.0, 3.0]]}
    paint = PaintedLanes(_through_road() + [zebra])
    assert paint.stop_lines_ahead(*CAR) == [] and paint.masked_cross_paint(*CAR) == []
    assert "crosswalk" in (pl.__doc__ or "").lower() and "not labelled" in (pl.__doc__ or "").lower()
    print("  crossing_white: no bar, no mask; documented as not labelled")


def main() -> None:
    check_isolation()
    check_heading_roles()
    check_through_road_lane_gt_unchanged()
    check_stop_bar_is_labelled_not_a_lane()
    check_diagonal_guide_is_masked()
    check_tight_curves_and_corner_are_not_stop_lines()
    check_writer_refuses_gt_jsonl()
    check_cli_sidecar()
    check_cli_reads_recorder_pose()
    check_slanted_stroke_is_not_a_flat_stop_bar()
    check_close_strokes_are_not_averaged()
    check_bars_carry_z()
    check_masks_are_split_from_bars()
    check_ego_lane_flag()
    check_crosswalk_paint_is_documented_unlabelled()
    print("test_stopline_labels: OK")


if __name__ == "__main__":
    main()
