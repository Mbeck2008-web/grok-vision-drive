#!/usr/bin/env python3
"""lane_lines v2: a solid double yellow centre line is ONE ``double_solid_yellow`` feature. No BeamNG, no GPU.

Real data: west_coast_usa decals cut to four areas (``tests/fixtures/lane_lines/wcusa_lane_lines_decals.json.gz``,
verbatim from the level's DecalRoads; ``decal`` = index in the full 12752-decal list) and clip028 state rows
199-201 (``clip028_state_f199_f201.jsonl.gz``, verbatim from drift_eval clip_028_sharp_curve_west_coast_usa).
Synthetic decals are straight or offset polylines built here.
"""
from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures" / "lane_lines"

try:  # main has no lane-line class emitter; the f200 check reports what main gives instead
    from python.debug import lane_lines as LL
except ImportError:  # pragma: no cover - only on a tree without lane_lines (fail-first on main)
    LL = None


def _fixture(name: str) -> list[dict]:
    with gzip.open(FIX / "wcusa_lane_lines_decals.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)[name]["decals"]


def _state_rows() -> list[dict]:
    with gzip.open(FIX / "clip028_state_f199_f201.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _row(i: int) -> dict:
    return next(r for r in _state_rows() if r["i"] == i)


def _line(material: str, x0: float, y0: float, x1: float, y1: float, z: float = 0.0, w: float = 0.2, n: int = 11, pid: str | None = None):
    """Straight decal from (x0, y0) to (x1, y1), n nodes."""
    nodes = [[x0 + (x1 - x0) * k / (n - 1), y0 + (y1 - y0) * k / (n - 1), z, w] for k in range(n)]
    return {"material": material, "nodes": nodes, "persistentId": pid or f"{material}-{x0}-{y0}-{z}"}


def _diverging(material: str, x0: float, gap0: float, slope: float, y0: float, y1: float, z: float = 0.0, w: float = 0.2):
    """Decal whose x moves by ``slope`` m per m of y from ``x0 + gap0`` (a line converging on / leaving x0)."""
    n = 21
    nodes = [[x0 + gap0 + slope * (y0 + (y1 - y0) * k / (n - 1) - y0), y0 + (y1 - y0) * k / (n - 1), z, w] for k in range(n)]
    return {"material": material, "nodes": nodes, "persistentId": f"{material}-div-{gap0}-{slope}"}


EGO = ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])


def _classes(decals: list[dict]) -> list[tuple[str, tuple]]:
    lm = LL.LaneLineMap(decals)
    return sorted((f["cls"], tuple(s["pid"] for s in f["strokes"])) for f in lm.lines_at(*EGO))


def _doubles(feats):
    return [f for f in feats if f["cls"] == "double_solid_yellow"]


# ---------------------------------------------------------------- fail-first, real clip028 f200


def check_f200_one_double_feature() -> None:
    """clip028 f200: the double yellow (line_yellow 8763 + 8765 inside line_yellowblack 8766) is one feature."""
    decals = _fixture("clip028_f200")
    row = _row(200)
    if LL is None:
        near = sorted((d["decal"], d["material"]) for d in decals if d["decal"] in (8763, 8765, 8766))
        lines = [d for d, m in near]
        raise AssertionError(
            f"main: no lane-line class / pairing; the f200 double yellow is {len(lines)} separate paint decals {near} "
            f"(one line each in PaintedLanes, line_yellow x2 = 2 single solid yellow lines), expected exactly 1 "
            f"double_solid_yellow feature")
    lm = LL.LaneLineMap(decals)
    lab = LL.validate_lane_lines_row(LL.label_row(lm, row))
    assert lab["v"] == LL.LANE_LINES_VERSION == 2, lab["v"]
    on_paint = [f for f in lab["lines"] if {s["decal"] for s in f["strokes"]} & {8763, 8765, 8766}]
    dbl = _doubles(on_paint)
    assert len(dbl) == 1, f"f200: {len(dbl)} double features on the double yellow: {[(f['id'], f['cls']) for f in on_paint]}"
    d = dbl[0]
    assert [s["decal"] for s in d["strokes"]] == [8766, 8763, 8765], d["strokes"]
    assert [s["material"] for s in d["strokes"]] == ["line_yellowblack", "line_yellow", "line_yellow"]
    assert all(s["pid"] for s in d["strokes"])
    # the two line_yellow strokes are not ALSO single lines along the double: their solid_yellow remainders
    # touch the double only at the end of the band (<= 2 samples within 0.35 m of it)
    dp = d["pts"]
    for f in on_paint:
        if f is d:
            continue
        assert f["cls"] == "solid_yellow", f["cls"]
        close = sum(1 for p in f["pts"] if min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in dp) <= 0.35)
        assert close <= 2, f"solid_yellow {f['strokes'][0]['decal']} runs along the double for {close} samples"
    print(f"  f200: 1 double_solid_yellow (strokes 8766+8763+8765), remainders {[f['strokes'][0]['decal'] for f in on_paint if f is not d]}")


def check_cli_real_clip028_default_path() -> None:
    """Production entry (scripts/label_lane_lines.py, no flags) on real clip028 rows: f200 has one double."""
    decals = _fixture("clip028_f200")
    with tempfile.TemporaryDirectory() as td:
        rec = Path(td) / "clip028"
        rec.mkdir()
        (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _state_rows()), encoding="utf-8")
        dfile = Path(td) / "decals.json"
        dfile.write_text(json.dumps(decals), encoding="utf-8")
        cli = [sys.executable, str(ROOT / "scripts" / "label_lane_lines.py"), str(rec)]
        r = subprocess.run(cli + ["--decals", str(dfile)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = LL.read_lane_lines(rec / "lane_lines.jsonl")
        f200 = next(x for x in rows if x["i"] == 200)
        dbl = [f for f in _doubles(f200["lines"]) if {s["decal"] for s in f["strokes"]} & {8763, 8765, 8766}]
        assert len(dbl) == 1 and {s["decal"] for s in dbl[0]["strokes"]} == {8763, 8765, 8766}, dbl
        # fail closed: no decals, unreadable decals, decals without lane paint -> exit 2 and NO file
        for extra, why in (([], "no decal source"), (["--decals", str(Path(td) / "missing.json")], "unreadable"),
                           (["--decals", str(Path(td) / "nopaint.json")], "no lane paint")):
            (Path(td) / "nopaint.json").write_text(json.dumps([{"material": "road_asphalt_2lane", "nodes": [[0, 0, 0, 8], [0, 9, 0, 8]]}]))
            out = rec / f"ll_{len(extra)}_{why[:2]}.jsonl"
            r = subprocess.run(cli + extra + ["--out", out.name], capture_output=True, text=True)
            assert r.returncode == 2 and not out.exists(), (why, r.returncode, r.stdout)
            want = {"no decal source": "is required", "unreadable": "cannot read decals", "no lane paint": "no lane-line paint"}[why]
            assert want in r.stdout, (why, r.stdout)  # refused for the right reason
        # overwrite / gt.jsonl / missing state.jsonl: exit 2, no write (docstring: never overwrites an
        # existing file or gt.jsonl). Locks Skeptic E1, E2, E3, E1+E10.
        out = rec / "lane_lines.jsonl"
        first = out.read_bytes()
        r = subprocess.run(cli + ["--decals", str(dfile)], capture_output=True, text=True)
        assert r.returncode == 2 and out.read_bytes() == first, (r.returncode, r.stdout, r.stderr)
        assert "refusing to overwrite" in r.stdout, r.stdout
        r = subprocess.run(cli + ["--decals", str(dfile), "--out", "gt.jsonl"], capture_output=True, text=True)
        assert r.returncode == 2 and not (rec / "gt.jsonl").exists(), (r.returncode, r.stdout, r.stderr)
        assert "refusing to overwrite" in r.stdout, r.stdout
        nostate = Path(td) / "nostate"
        nostate.mkdir()
        r = subprocess.run(cli[:2] + [str(nostate), "--decals", str(dfile), "--out", "lane_lines.jsonl"],
                           capture_output=True, text=True)
        assert r.returncode == 2 and not (nostate / "lane_lines.jsonl").exists(), (r.returncode, r.stdout, r.stderr)
        assert "missing" in r.stdout, r.stdout
    print("  CLI default path: f200 one double; missing / unreadable / paint-less decals, overwrite, gt.jsonl, missing state: exit 2 with no file")


# ---------------------------------------------------------------- positives


def check_real_pair_midline() -> None:
    """Pure line_yellow pair 8611/8685 (0.25 m apart, no band): one feature, geometry = midline, both ids."""
    lm = LL.LaneLineMap(_fixture("pair_8611_8685"))
    dbl = [f for f in lm.features if f["cls"] == "double_solid_yellow" and {s["decal"] for s in f["strokes"]} & {8611, 8685}]
    assert len(dbl) == 1, [(f["strokes"]) for f in dbl]
    f = dbl[0]
    assert sorted(s["decal"] for s in f["strokes"]) == [8611, 8685], f["strokes"]
    assert 0.20 < f["spacing_m"] <= 0.30 and f["overlap_m"] >= 50.0, (f["spacing_m"], f["overlap_m"])
    A = next(s for s in lm.strokes if s["decal"] == 8611)
    B = next(s for s in lm.strokes if s["decal"] == 8685)
    da, _, _, _ = lm._project({"pts": f["pts"]}, A)
    db, _, _, _ = lm._project({"pts": f["pts"]}, B)
    assert max(abs(da - db)) < 0.03, max(abs(da - db))  # midway between the two strokes
    print(f"  real pair 8611/8685: one double, spacing {f['spacing_m']} m over {f['overlap_m']} m, midline |da-db| < 0.03 m")


def check_synthetic_pair_and_band() -> None:
    pair = [_line("line_yellow", -0.15, -20, -0.15, 40, pid="A"), _line("line_yellow", 0.15, -20, 0.15, 40, pid="B")]
    got = _classes(pair)
    assert got == [("double_solid_yellow", ("A", "B"))], got
    band = [_line("line_yellowblack", 0.0, -20, 0.0, 40, w=0.6, pid="Y")]
    assert _classes(band) == [("double_solid_yellow", ("Y",))]
    assert _classes(band + pair) == [("double_solid_yellow", ("Y", "A", "B"))], _classes(band + pair)
    print("  synthetic: pair -> 1 double (A, B); yellowblack -> 1 double; both together -> 1 double (Y, A, B)")


# ---------------------------------------------------------------- negatives


def check_single_solid_yellow_stays_single() -> None:
    got = _classes([_line("line_yellow", 0.0, -20, 0.0, 40, pid="S")])
    assert got == [("solid_yellow", ("S",))], got
    got = _classes([_line("m_line_yellow", 0.0, -20, 0.0, 40, pid="S"), _line("line_white", 3.5, -20, 3.5, 40, pid="W")])
    assert got == [("solid_white", ("W",)), ("solid_yellow", ("S",))], got
    print("  single solid yellow stays solid_yellow")


def check_solid_plus_dashed_is_not_double() -> None:
    got = _classes([_line("line_yellow", -0.15, -20, -0.15, 40, pid="S"), _line("line_dashed_short_yellow", 0.15, -20, 0.15, 40, pid="D")])
    assert got == [("dashed_yellow", ("D",)), ("solid_yellow", ("S",))], got
    print("  solid + dashed yellow 0.30 m apart: two features, no double")


def check_close_lines_of_two_roads_do_not_merge() -> None:
    # (1) two yellow edges of two roads converging at a junction: inside the band for ~13 m, but the spacing
    #     sweeps 0.03 m/m (a double keeps it)
    conv = [_line("line_yellow", 0.0, -20, 0.0, 40, pid="E1"), _diverging("line_yellow", 0.0, 0.05, 0.03, -20, 40)]
    assert not _doubles([{"cls": c} for c, _ in _classes(conv)]), _classes(conv)
    # (2) 0.30 m apart in plan, but one is on a deck 5 m up
    deck = [_line("line_yellow", -0.15, -20, -0.15, 40, pid="L"), _line("line_yellow", 0.15, -20, 0.15, 40, z=5.0, pid="U")]
    lm = LL.LaneLineMap(deck)
    assert not [f for f in lm.features if f["cls"] == "double_solid_yellow"], "pair across decks"
    # (3) two white lines 0.30 m apart are never a double yellow
    ww = [_line("line_white", -0.15, -20, -0.15, 40, pid="W1"), _line("line_white", 0.15, -20, 0.15, 40, pid="W2")]
    assert _classes(ww) == [("solid_white", ("W1",)), ("solid_white", ("W2",))], _classes(ww)
    # (4) real: two parallel line_yellow 0.84 m apart over 61 m (9530/9700)
    lm = LL.LaneLineMap(_fixture("wide_9530_9700"))
    bad = [f for f in lm.features if f["cls"] == "double_solid_yellow" and {s["decal"] for s in f["strokes"]} & {9530, 9700}]
    assert not bad, bad
    # (5) real hatch: ladder of short parallel stripes 1947..1951 ~0.47 m apart
    lm = LL.LaneLineMap(_fixture("hatch_1947_1951"))
    bad = [f for f in lm.features if f["cls"] == "double_solid_yellow" and {s["decal"] for s in f["strokes"]} & {1948, 1949, 1950}]
    assert not bad, [[s["decal"] for s in f["strokes"]] for f in bad]
    # (6) a duplicate decal on top of a line (0.05 m) is not a double
    dup = [_line("line_yellow", 0.0, -20, 0.0, 40, pid="D1"), _line("line_yellow", 0.05, -20, 0.05, 40, pid="D2")]
    assert not _doubles([{"cls": c} for c, _ in _classes(dup)]), _classes(dup)
    # (7) inward-converging: gap 0.90 m -> 0 over 30 m (slope -0.030 m/m). A mutant that drops abs()
    #     and keeps "slope <= 0.01" (Skeptic T4) would accept every inward pair.
    inw = [_line("line_yellow", 0.0, 0.0, 0.0, 30.0, pid="I1"),
           _diverging("line_yellow", 0.0, 0.90, -0.030, 0.0, 30.0)]
    assert not _doubles([{"cls": c} for c, _ in _classes(inw)]), _classes(inw)
    print("  junction-converging, inward-converging, cross-deck, white pair, real 0.84 m pair, real hatch, duplicate: no double")


# ---------------------------------------------------------------- boundaries (just inside / just outside)


def _pairs(gap: float, length: float = 60.0, w: float = 0.2) -> bool:
    d = [_line("line_yellow", -gap / 2, -20, -gap / 2, -20 + length, w=w, n=max(2, int(length) + 1), pid="A"),
         _line("line_yellow", gap / 2, -20, gap / 2, -20 + length, w=w, n=max(2, int(length) + 1), pid="B")]
    return any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)


def check_boundaries() -> None:
    assert LL.PAIR_MAX_GAP_M == 0.60 and LL.PAIR_MIN_OVERLAP_M == 3.0 and LL.PAIR_MAX_GAP_SLOPE == 0.01
    assert _pairs(0.59) and not _pairs(0.61), "upper spacing bound 0.60 m"
    assert _pairs(0.21) and not _pairs(0.19), "lower spacing bound = mean stroke width 0.20 m"
    assert _pairs(0.36, w=0.3) and not _pairs(0.29, w=0.3), "lower bound follows the stroke width (0.30 m strokes)"
    assert _pairs(0.30, length=3.5) and not _pairs(0.30, length=2.5), "overlap minimum 3.0 m"
    # staggered strokes: only the stretch where each is beside the other counts (not paint past an end)
    for b0, want in ((7.2, False), (6.4, True)):  # overlap 2.8 m / 3.6 m
        d = [_line("line_yellow", -0.15, 0.0, -0.15, 10.0, pid="A"), _line("line_yellow", 0.15, b0, 0.15, b0 + 10.0, pid="B")]
        got = any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)
        assert got == want, ("staggered", b0, got)
    # spacing trend: 0.25 m growing at 0.008 m/m stays a double; 0.012 m/m is a converging pair
    for slope, want in ((0.008, True), (0.012, False)):
        d = [_line("line_yellow", 0.0, 0, 0.0, 28, pid="A"), _diverging("line_yellow", 0.0, 0.22, slope, 0, 28)]
        got = any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)
        assert got == want, (slope, got)
    # the rule is abs(slope): a closing pair at -0.008 still pairs, -0.012 does not (locks T4).
    # length 16 m, start gap 0.40 m so both stay inside the 0.20-0.60 m band (0.40±0.128 / 0.40±0.192).
    for slope, want in ((-0.008, True), (-0.012, False)):
        d = [_line("line_yellow", 0.0, 0, 0.0, 16, pid="A"), _diverging("line_yellow", 0.0, 0.40, slope, 0, 16)]
        got = any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)
        assert got == want, (slope, got)
    # mixed widths 0.20 / 0.30: lower bound is the mean (0.25 m). 0.26 pairs, 0.24 does not
    # (locks S4 "width_a only" and S5 "max width").
    for gap, want in ((0.26, True), (0.24, False)):
        d = [_line("line_yellow", -gap / 2, -20, -gap / 2, 40, w=0.20, n=61, pid="A"),
             _line("line_yellow", gap / 2, -20, gap / 2, 40, w=0.30, n=61, pid="B")]
        got = any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)
        assert got == want, ("mixed-width", gap, got)
    # same surface: 0.4 m apart in height pairs, 0.6 m does not
    for dz, want in ((0.4, True), (0.6, False)):
        d = [_line("line_yellow", -0.15, -20, -0.15, 40, pid="A"), _line("line_yellow", 0.15, -20, 0.15, 40, z=dz, pid="B")]
        got = any(f["cls"] == "double_solid_yellow" for f in LL.LaneLineMap(d).features)
        assert got == want, (dz, got)
    # band absorption: a stroke 0.28 m off the yellowblack centre joins it, 0.32 m does not
    for off, want in ((0.28, True), (0.32, False)):
        d = [_line("line_yellowblack", 0.0, -20, 0.0, 40, w=0.6, pid="Y"), _line("line_yellow", off, -20, off, 40, pid="S")]
        got = _classes(d)
        joined = got == [("double_solid_yellow", ("Y", "S"))]
        assert joined == want, (off, got)
    print("  boundaries: spacing 0.59/0.61, 0.21/0.19 (0.36/0.29 at 0.3 m width; mixed 0.20/0.30: 0.26/0.24), "
          "overlap 3.5/2.5 m, slope ±0.008/±0.012, dz 0.4/0.6, band 0.28/0.32: inside pairs, outside does not")


# ---------------------------------------------------------------- consumers fail closed


def check_consumers_fail_closed() -> None:
    row = {"v": 2, "i": 0, "t": 0.0, "map": None, "lines": [
        {"id": 0, "cls": "double_solid_yellow", "strokes": [{"decal": 1, "pid": "a", "material": "line_yellow"},
                                                            {"decal": 2, "pid": "b", "material": "line_yellow"}],
         "pts": [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]], "spacing_m": 0.3, "overlap_m": 5.0}]}
    LL.validate_lane_lines_row(row)

    def rejects(fn, frag):
        try:
            fn()
        except LL.LaneLinesError as e:
            assert frag in str(e), (frag, str(e))
            return
        raise AssertionError(f"accepted, expected rejection on {frag!r}")

    rejects(lambda: LL.validate_lane_lines_row(row, supported_versions=(1,)), "unsupported lane_lines version")
    rejects(lambda: LL.validate_lane_lines_row(dict(row, v=1), supported_versions=(1, 2)), "not in lane_lines v1 classes")
    rejects(lambda: LL.validate_lane_lines_row(dict(row, v=3), supported_versions=(1, 2, 3)), "unsupported lane_lines version")
    rejects(lambda: LL.validate_lane_lines_row(dict(row, v=True)), "unsupported lane_lines version")
    odd = json.loads(json.dumps(row)); odd["lines"][0]["cls"] = "double_dashed_yellow"
    rejects(lambda: LL.validate_lane_lines_row(odd), "not in lane_lines v2 classes")
    one = json.loads(json.dumps(row)); one["lines"][0]["strokes"].pop()
    rejects(lambda: LL.validate_lane_lines_row(one), "double_solid_yellow needs")
    white = json.loads(json.dumps(row)); white["lines"][0]["strokes"][1]["material"] = "line_white"
    rejects(lambda: LL.validate_lane_lines_row(white), "double_solid_yellow needs")
    extra = json.loads(json.dumps(row)); extra["extra"] = 1
    rejects(lambda: LL.validate_lane_lines_row(extra), "unknown")
    line_extra = json.loads(json.dumps(row)); line_extra["lines"][0]["foo"] = 1
    rejects(lambda: LL.validate_lane_lines_row(line_extra), "keys must be")
    stroke_extra = json.loads(json.dumps(row)); stroke_extra["lines"][0]["strokes"][0]["foo"] = 1
    rejects(lambda: LL.validate_lane_lines_row(stroke_extra), "strokes must be")
    two_solid = json.loads(json.dumps(row)); two_solid["lines"][0]["cls"] = "solid_yellow"
    rejects(lambda: LL.validate_lane_lines_row(two_solid), "solid_yellow has")
    band_white = json.loads(json.dumps(row))
    band_white["lines"][0]["strokes"][0]["material"] = "line_yellowblack"
    band_white["lines"][0]["strokes"][1]["material"] = "line_white"
    rejects(lambda: LL.validate_lane_lines_row(band_white), "double_solid_yellow needs")
    three = json.loads(json.dumps(row))
    three["lines"][0]["strokes"].append({"decal": 3, "pid": "c", "material": "line_yellow"})
    rejects(lambda: LL.validate_lane_lines_row(three), "double_solid_yellow needs")
    rejects(lambda: LL.render_role("double_dashed_yellow"), "no render role")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lane_lines.jsonl"
        p.write_text(json.dumps(row) + "\n")
        rejects(lambda: LL.read_lane_lines(p, supported_versions=(1,)), "unsupported lane_lines version")
    assert LL.render_role("double_solid_yellow")[1] == (255, 255, 255)  # centre line -> white
    assert LL.render_role("solid_white")[1] == (0, 255, 255)            # near edge -> yellow (BGR)
    # runtime viz contracts carry paint colour only (white|yellow); a class name in their paint field is
    # rejected (occ_out raises) or the lane is dropped (cpp_publisher), never drawn as some other paint
    from python.perception import occ_out as oo
    try:
        oo._enum("double_solid_yellow", oo.LANE_PAINTS, "lanes[0].paint")
    except oo.OccOutError:
        pass
    else:
        raise AssertionError("occ_out accepted a lane-line class as paint")
    try:
        oo._keys({"paint": "yellow", "pts": [], "conf": [], "observed": [], "cls": "double_solid_yellow"}, oo.LANE_KEYS, "lanes[0]")
    except oo.OccOutError:
        pass
    else:
        raise AssertionError("occ_out accepted a cls field on a lane")
    from python.viz import cpp_publisher as cp
    msg = cp.build_scene_message({"lanes_ext": [{"pts": [[0, 0], [0, 5]], "paint": "double_solid_yellow"}]})
    assert msg["lanes"] == [], msg["lanes"]
    print("  consumers: v1 reader rejects v2 rows / the double class; unknown class/version/strokes rejected; "
          "renderer has no default; occ_out raises, cpp_publisher drops")


def check_material_table_complete() -> None:
    from python.debug.painted_lanes import LANE_LINE_MATERIALS
    assert set(LL.MATERIAL_CLASS) == set(LANE_LINE_MATERIALS)
    assert LL.MATERIAL_CLASS["line_yellowblack"] == "double_solid_yellow"
    assert LL.MATERIAL_CLASS["line_yellow"] == "solid_yellow" and LL.MATERIAL_CLASS["line_white"] == "solid_white"
    assert set(LL.LANE_LINE_CLASSES_BY_VERSION[2]) - set(LL.LANE_LINE_CLASSES_BY_VERSION[1]) == {"double_solid_yellow"}
    print("  material -> class table covers LANE_LINE_MATERIALS; v2 = v1 + double_solid_yellow")


def check_live_path_never_imports_lane_lines() -> None:
    import ast
    files = [ROOT / "python" / "run_vision.py", ROOT / "python" / "control" / "actuate.py",
             ROOT / "python" / "planning" / "path_predictor.py"]
    files += sorted((ROOT / "python" / "perception").glob("*.py")) + sorted((ROOT / "python" / "viz").glob("*.py"))
    for p in files:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any("lane_lines" in m for m in mods), f"{p.relative_to(ROOT)} imports lane_lines"
    print("  live path / viz never import lane_lines")


def main() -> None:
    check_f200_one_double_feature()
    check_cli_real_clip028_default_path()
    check_real_pair_midline()
    check_synthetic_pair_and_band()
    check_single_solid_yellow_stays_single()
    check_solid_plus_dashed_is_not_double()
    check_close_lines_of_two_roads_do_not_merge()
    check_boundaries()
    check_consumers_fail_closed()
    check_material_table_complete()
    check_live_path_never_imports_lane_lines()
    print("test_lane_line_classes: OK")


if __name__ == "__main__":
    main()
