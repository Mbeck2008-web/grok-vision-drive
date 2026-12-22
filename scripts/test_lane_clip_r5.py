#!/usr/bin/env python3
"""#297 r5 (Skeptic pre-gate on 8c3fd4d): the own-lane clip in the shipped path.

1. The REAL CLI entry (label_stoplines.main) on raw recorder rows of clip003 (tests/fixtures/michael_frames_r5/
   f1_raw_state.json.gz, rows 196..240), with the production defaults (no --roads / --map: the roads dir is the data
   root's, python/data/data_root.roads_dir, here GVD_DATA_DIR -> a temp dir holding the roads fixture; the map comes
   from the rows). Bar 6622 must come out clipped: both ends <= 0.3 m from its own bounding lines
   (test_endpoint_gate_r5.gate_bar). The clip has no cam stamp, so the rows are stamped here with cam_stamp_fixture.
   stamped (cap_est = the row's own pose read: a zero-lag TEST stamp, not a measured one); the clip is world-frame, so
   the stamp only selects the pose the bars are read at.
2. Missing lane ribbons fail closed: no roads dump for the map -> exit 2, a reason, no sidecar; label_rows on a
   PaintedLanes without lanes -> every row untrainable (no_lane_ribbons), no bars.
3. Own lane is the approach's ribbon, not the nearest ribbon of any road: SYNTHETIC junction mouth (labelled; the real
   frames do not separate this, logs/p297r5/ribbon_probe.txt) where a cross street's ribbon middle runs along the bar
   0.2 m from its middle and the own approach's middle is 0.8 m away. The bar end past the own lane's unpainted edge
   must be cut to that edge.
4. Paint priority threshold BAR_EDGE_SNAP_M = 1.2 m (justified in logs/p297r5/endpoint_gate.md from the measured
   offsets): a solid line 0.978 m (the largest measured own-paint offset, 6670/4389) or 1.15 m off the ribbon edge is
   the bound (end kept on it); one 1.30 m off is not (end cut to the edge).
"""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from python.debug.painted_lanes import PaintedLanes  # noqa: E402
import label_stoplines as ls  # noqa: E402
import test_endpoint_gate_r5 as g  # noqa: E402
import test_michael_frames_r5 as m  # noqa: E402
from cam_stamp_fixture import stamped  # noqa: E402
from synth_roads_fixture import ribbon  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
END_M = 0.3


class _DataDir:
    """GVD_DATA_DIR -> ``path`` for the block (the production default roads dir is <data root>/roads)."""

    def __init__(self, path: Path) -> None:
        self.path, self.old = path, None

    def __enter__(self):
        self.old = os.environ.get("GVD_DATA_DIR")
        os.environ["GVD_DATA_DIR"] = str(self.path)

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("GVD_DATA_DIR", None)
        else:
            os.environ["GVD_DATA_DIR"] = self.old


def _raw_rows() -> list[dict]:
    return json.load(gzip.open(FIX / "michael_frames_r5" / "f1_raw_state.json.gz", "rt"))["rows"]


def _write_clip(root: Path) -> tuple[list[dict], list, list]:
    rows = stamped(_raw_rows())
    (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fr, ids, decals, *_ = m._frame("f1")
    (root / "decals.json").write_text(json.dumps(decals), encoding="utf-8")
    return rows, ids, decals


def check_cli_clips_6622_on_raw_state() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clip, data = tmp / "clip003", tmp / "data"
        clip.mkdir()
        (data / "roads").mkdir(parents=True)
        shutil.copy(FIX / "roads" / "west_coast_usa.json.gz", data / "roads" / "west_coast_usa.json.gz")
        rows, ids, decals = _write_clip(clip)
        buf = io.StringIO()
        with _DataDir(data), redirect_stdout(buf):
            code = ls.main([str(clip), "--decals", str(clip / "decals.json"), "--out", "stoplines.jsonl"])
        assert code == 0, (code, buf.getvalue())
        out = [json.loads(x) for x in (clip / "stoplines.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(out) == len(rows), (len(out), len(rows))
        k = next(i for i, r in enumerate(rows) if r["i"] == 204)
        row = out[k]
        assert row.get("trainable") is True, row
        e = rows[k]["ego"]
        p0 = np.asarray(e["pos"][:2], float)
        f = np.asarray(e["dir"][:2], float)
        f /= np.hypot(*f)
        r = np.asarray([f[1], -f[0]])
        got = {}
        for b in row["bars"]:
            if b.get("src") != "stop_line":
                continue
            A, B = m._world(b, p0, f, r)
            st = m._painted_stroke(A, B, decals, ids)
            if st is not None:
                got[st[0]] = (A, B)
        assert 6622 in got, ("CLI f204: no bar 6622", sorted(got))
        A, B = got[6622]
        res = g.gate_bar(A, B, decals, ids, 6622)
        assert res["ribbon"] is not None, res
        for end in ("A", "B"):
            assert res[end][0] <= END_M, (f"CLI f204 bar 6622 end {end} {res[end][0]:.3f} m from its own bounding line {res[end][1]} (ribbon {res['ribbon']})",)
        print(f"  CLI (production defaults) on raw clip003 rows: f204 bar 6622 ribbon {res['ribbon']} A {res['A'][0]:.3f} ({res['A'][1]}) "
              f"B {res['B'][0]:.3f} ({res['B'][1]}), L {float(np.hypot(*(B - A))):.3f} m; {sum(1 for o in out if o.get('trainable'))}/{len(out)} rows trainable (test stamp)")


def check_cli_missing_roads_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clip, empty = tmp / "clip003", tmp / "data_without_roads"
        clip.mkdir()
        empty.mkdir()
        rows, ids, decals = _write_clip(clip)
        for extra, env in (([], empty), (["--roads", str(empty)], empty), (["--roads", str(FIX / "roads"), "--map", "no_such_map"], empty)):
            buf = io.StringIO()
            with _DataDir(env), redirect_stdout(buf):
                code = ls.main([str(clip), "--decals", str(clip / "decals.json"), "--out", "stoplines.jsonl", *extra])
            text = buf.getvalue()
            assert code == 2, (extra, code, text)
            assert "fail closed" in text and "no lane ribbons" in text, (extra, text)
            assert not (clip / "stoplines.jsonl").exists(), (extra, "a sidecar was written without lane ribbons")
        # library entry: no lanes -> no bars on any row, explicit reason
        out = ls.label_rows(PaintedLanes(decals), rows)
        assert len(out) == len(rows) and all(o.get("trainable") is False and o.get("untrainable_reason") == "no_lane_ribbons"
                                             and not o.get("bars") for o in out), out[:2]
    print("  missing roads (default dir, --roads empty, unknown --map): exit 2 'no lane ribbons ... fail closed', no sidecar; "
          "label_rows without lanes: all rows untrainable no_lane_ribbons, 0 bars")


def _line(pts, w=0.15, mat="line_white"):
    return {"material": mat, "nodes": [[x, y, 0.0, w] for x, y in pts]}


def _bar_x(decals, lanes, pos=(0.0, 0.0)) -> tuple[float, float]:
    """(xa, xb) world x of the one stop_line bar 10 m ahead of a car at ``pos`` facing +y (bar drawn along x)."""
    out = ls.label_row(PaintedLanes(decals, lanes=lanes), {"t": 0.0, "ego": {"pos": [pos[0], pos[1], 0.0], "dir": [0.0, 1.0, 0.0]}})
    bars = [b for b in out["bars"] if b.get("src") == "stop_line"]
    assert len(bars) == 1, bars
    xs = sorted([pos[0] + float(bars[0]["xa"]), pos[0] + float(bars[0]["xb"])])
    return xs[0], xs[1]


def check_nearest_ribbon_of_another_road_is_not_own() -> None:
    """SYNTHETIC junction mouth: own approach = one-way lane along +y, middle x = 0.8, edges x = -0.95 / 2.55 (right
    edge painted by a white line the bar ends on, left edge unpainted); cross street ribbon along x, middle y = 10.2,
    7 m wide (its middle passes 0.2 m from the bar middle, nearer than the own lane's 0.8 m). Stop bar y = 10 from
    x = -2.5 to 2.55: 1.55 m past the own lane's unpainted left edge -> cut to x = -0.95."""
    own = ribbon("own", [(0.8, float(y)) for y in range(-40, 13, 4)], 1.75)
    cross = ribbon("cross", [(float(x), 10.2) for x in range(-30, 31, 5)], 3.5)
    decals = [_line([(2.55, float(y)) for y in range(-40, 11, 2)]), _line([(-2.5, 10.0), (2.55, 10.0)], w=0.3)]
    xa, xb = _bar_x(decals, [{"id": k, **{e: [p[e] for p in rb["edges"]] for e in ("left", "right", "middle")}}
                             for k, rb in (("cross", cross), ("own", own))], pos=(0.8, 0.0))
    assert abs(xa - (-0.95)) <= END_M and abs(xb - 2.55) <= END_M, ("synthetic mouth: bar not held to its own lane", round(xa, 3), round(xb, 3))
    print(f"  synthetic junction mouth: cross-street ribbon nearer the bar middle (0.2 vs 0.8 m) is not the own lane; bar x {xa:.3f}..{xb:.3f} (own edges -0.950 / 2.550)")


def check_paint_priority_threshold() -> None:
    """Own lane along +y, edges x = -1.75 / 1.75; left edge painted (bar A on it). Right: a white line at 1.75 + d and the
    bar ending on it. d <= BAR_EDGE_SNAP_M (1.2): the paint is the bound, end kept; d = 1.30: cut to the edge."""
    lane = ribbon("own", [(0.0, float(y)) for y in range(-40, 13, 4)], 1.75)
    lanes = [{"id": "own", **{e: [p[e] for p in lane["edges"]] for e in ("left", "right", "middle")}}]
    got = {}
    for d in (0.978, 1.15, 1.30):
        xr = 1.75 + d
        decals = [_line([(-1.75, float(y)) for y in range(-40, 11, 2)]), _line([(xr, float(y)) for y in range(-40, 11, 2)]),
                  _line([(-1.75, 10.0), (xr, 10.0)], w=0.3)]
        xa, xb = _bar_x(decals, lanes)
        got[d] = (xa, xb)
        assert abs(xa - (-1.75)) <= 0.05, (d, xa)
        want = xr if d <= 1.2 else 1.75
        assert abs(xb - want) <= 0.05, (f"paint {d:.3f} m off the edge: end at {xb:.3f}, want {want:.3f}",)
    print("  paint priority: line 0.978 / 1.15 m off the edge keeps the end on it ("
          + ", ".join(f"{got[d][1]:.3f}" for d in (0.978, 1.15)) + f"); 1.30 m off -> cut to the edge ({got[1.30][1]:.3f})")


def main() -> int:
    check_cli_clips_6622_on_raw_state()
    check_cli_missing_roads_fails_closed()
    check_nearest_ribbon_of_another_road_is_not_own()
    check_paint_priority_threshold()
    print("test_lane_clip_r5: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
