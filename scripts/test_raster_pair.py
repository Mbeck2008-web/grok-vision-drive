#!/usr/bin/env python3
"""Argus raster piece 1: (clip, i, cam) pairing, capture-stamp pose, respawn episodes, coverage table.

``python/raster/pair.py`` (offline only; nothing at runtime imports it):

* join: one pair per (clip, i, cam). The state row, the gt row (same ``i``) and the cam's colour / depth /
  sem files join on ``i`` and ``cam`` only. A gt row with the same ``t`` but another ``i`` is not joined.
* pose: the ego pose at the frame's capture stamp (``capture_stamp``), not at the row's ``t``. A synthetic
  car with a known stamp offset must come out ``speed * offset`` behind the row pose. No stamp, or a
  stamp the poses cannot bracket: the row pose, marked ``unstamped``.
* episodes: a respawn is a pose jump between consecutive rows (``segment`` stays constant across it in real
  clips). Two respawns give three episodes, and no pose is interpolated across the cut.
* coverage table: per clip rows, span, cams, episodes, ego-lane valid @5 m, paint and double-yellow within
  60 m, traffic rows, stamped / unstamped frames, row-t vs stamp pose shift.
* edges: a missing cam row, duplicate keys, an empty clip.

Every check runs even after one fails, so a run on an older tree lists all that fail.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

NAN = float("nan")
DT = 0.1
SPEED = 10.0


def _lane_valid(five: bool) -> list[float]:
    valid = [0.0] * 14
    valid[0] = 1.0 if five else 0.0
    valid[13] = 1.0
    return valid


def _row(i: int, *, offset: float = 0.15, cams=("main",), x0: float = 0.0, y0: float = 0.0, t0: float = 1000.0,
         pc0: float = 5000.0, k: int | None = None, segment: str = "m#0", traffic: bool = False,
         stamp: bool = True) -> dict:
    """A car driving along +x at SPEED; row k (default i) is ``k * DT`` into the drive.

    Its ego sample is read at perf time ``pc0 + k*DT`` (window +-5 ms) and every cam frame is stamped
    ``offset`` seconds before that. So the frame's true pose is ``SPEED * offset`` behind the row pose.
    """
    k = i if k is None else k
    pcs = pc0 + k * DT
    row = {
        "i": i, "t": t0 + k * DT, "segment": segment,
        "ego": {"pos": [x0 + SPEED * k * DT, y0, 100.0], "dir": [1.0, 0.0, 0.0], "speed_mps": SPEED,
                "sim_t": 4000.0 + k * DT, "pc_before": pcs - 0.005, "pc_after": pcs + 0.005},
        "cams": {},
    }
    if traffic:
        row["traffic"] = [{"id": 1, "pos": [x0 + 30.0, y0, 100.0]}]
    for cam in cams:
        meta = {"file": f"raw/{cam}/000/{i:06d}.png", "t": t0 + k * DT - offset}
        if stamp:
            est = pcs - offset
            meta.update(cap_lo=est - 0.01, cap_est=est, cap_hi=est + 0.01, cap_unc_s=0.01, cap_how="changed", cap_clock="perf")
        else:
            meta.update(cap_lo=None, cap_est=None, cap_hi=None, cap_unc_s=None, cap_how="first", cap_clock=None)
        row["cams"][cam] = meta
        row["cams"][cam + "_depth"] = {"file": f"raw/{cam}_depth/000/{i:06d}.png"}
        row["cams"][cam + "_sem"] = {"file": f"raw/{cam}_sem/000/{i:06d}.png"}
    return row


def _gt(i: int, t: float, five: bool = True) -> dict:
    return {"i": i, "t": t, "tech": {"lane_gt": [NAN] * 13 + [0.0], "lane_gt_valid": _lane_valid(five)}}


def _drive(n: int, **kw) -> list[dict]:
    return [_row(i, **kw) for i in range(n)]


def _clip(rows, gt=None, cuts=None, name="clip_x", quality="train"):
    from python.raster.pair import ClipData

    return ClipData(name=name, state=rows, gt=list(gt or []), cuts=list(cuts or []), quality=quality)


def _close(a, b, tol=1e-6) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ----------------------------------------------------------------------------------------- join
def check_join_keys() -> None:
    from python.raster.pair import pair_clip

    rows = _drive(6, cams=("main", "wide", "narrow"))
    gt = [_gt(i, rows[i]["t"], five=(i % 2 == 0)) for i in range(6)]
    gt[4] = _gt(4, rows[4]["t"] + 123.0)  # same i, wrong t: still joined on i, counted as a t mismatch
    gt.append(_gt(99, rows[2]["t"]))  # same t as row 2, unknown i: an orphan, never joined on t
    res = pair_clip(_clip(rows, gt))
    keys = [(p.clip, p.i, p.cam) for p in res.pairs]
    assert len(keys) == len(set(keys)) == 18, len(keys)
    assert {p.cam for p in res.pairs} == {"main", "wide", "narrow"}, "depth/sem entries must not become pairs"
    p = next(p for p in res.pairs if (p.i, p.cam) == (3, "wide"))
    assert p.clip == "clip_x" and p.file == "raw/wide/000/000003.png", p.file
    assert p.depth_file == "raw/wide_depth/000/000003.png" and p.sem_file == "raw/wide_sem/000/000003.png"
    assert p.has_gt and p.lane5_valid is False, (p.has_gt, p.lane5_valid)
    assert next(q for q in res.pairs if (q.i, q.cam) == (2, "main")).lane5_valid is True
    assert res.coverage["gt_orphans"] == 1 and res.coverage["gt_t_mismatch"] == 1, res.coverage
    assert all(not q.has_gt for q in pair_clip(_clip(rows, [])).pairs)
    print("join: one pair per (clip, i, cam); gt joins on i only (orphan and t-mismatch counted); depth/sem attached OK")


# ----------------------------------------------------------------------------------------- pose
def check_stamp_pose_not_row_pose() -> None:
    from python.data import capture_stamp as cs
    from python.raster.pair import pair_clip

    rows = _drive(12, offset=0.15)
    res = pair_clip(_clip(rows))
    by = {p.i: p for p in res.pairs}
    for i in range(2, 12):
        p = by[i]
        want = rows[i]["ego"]["pos"][0] - SPEED * 0.15
        assert p.how == "stamped", (i, p.how)
        assert abs(p.pos[0] - want) < 1e-6 and abs(p.pos[1]) < 1e-9, (i, p.pos, want)
        assert abs(p.pose_shift_m - SPEED * 0.15) < 1e-6, (i, p.pose_shift_m)
        assert p.row_pos == rows[i]["ego"]["pos"] and p.pos != p.row_pos
        ref = cs.pose_bracket(rows, i, "main")
        assert ref["how"] == "stamped" and _close(ref["poses"][1]["pos"], p.pos), "differs from capture_stamp.pose_bracket"
        assert p.unc_m is not None and abs(p.unc_m - ref["unc_m"]) < 1e-6
    assert by[0].how == "unstamped" and by[0].pos == rows[0]["ego"]["pos"], "no ego sample before the stamp: row pose"
    print("pose: stamped pose is speed*offset behind the row pose and equals capture_stamp.pose_bracket's estimate OK")


def check_wide_offset_and_unstamped() -> None:
    from python.data import capture_stamp as cs
    from python.raster.pair import pair_clip

    rows = _drive(12, offset=0.45)  # 4.5 ticks back: capture_stamp.pose_bracket's 2-tick search gives up
    assert cs.pose_bracket(rows, 8, "main")["how"] == "unstamped"
    res = pair_clip(_clip(rows))
    by = {p.i: p for p in res.pairs}
    assert by[8].how == "stamped" and abs(by[8].pos[0] - (rows[8]["ego"]["pos"][0] - SPEED * 0.45)) < 1e-6, by[8]
    assert by[3].how == "unstamped" and by[3].pos == rows[3]["ego"]["pos"], "stamp precedes the first sample: row pose"
    rows = _drive(6, offset=0.15)
    rows[3] = _row(3, offset=0.15, stamp=False)
    rows[4]["cams"]["main"]["cap_clock"] = "wallclock"  # an unknown clock is not converted
    by = {p.i: p for p in pair_clip(_clip(rows)).pairs}
    assert by[3].how == "unstamped" and by[4].how == "unstamped" and by[3].pose_shift_m is None, (by[3].how, by[4].how)
    assert by[3].pos == rows[3]["ego"]["pos"] and by[5].how == "stamped"
    print("pose: stamps wider than 2 ticks still bracket; none / unknown clock / before-first-sample -> row pose, marked unstamped OK")


# ----------------------------------------------------------------------------------------- episodes
def _respawn_drive(jumps, per=8, dt_gap=(194.5, 58.9)) -> list[dict]:
    """``per`` rows, then a jump of ``jumps[0]`` m after a ``dt_gap[0]`` s gap, ... (like clip_026)."""
    rows, i, x0, t0, pc0 = [], 0, 0.0, 1000.0, 5000.0
    for seg in range(len(jumps) + 1):
        for k in range(per):
            rows.append(_row(i, x0=x0, t0=t0, pc0=pc0, k=k))
            i += 1
        if seg < len(jumps):
            x0 = x0 + SPEED * (per - 1) * DT + jumps[seg]
            t0 += per * DT + dt_gap[seg]
            pc0 += per * DT + dt_gap[seg]
    return rows


def check_respawn_split_two() -> None:
    from python.raster.pair import detect_episodes, pair_clip

    rows = _respawn_drive([558.7, 1906.9])
    eps = detect_episodes(rows)
    assert [(e.index, e.i0, e.i1) for e in eps] == [(0, 0, 7), (1, 8, 15), (2, 16, 23)], eps
    assert [e.start_reason for e in eps] == ["start", "jump", "jump"], eps
    assert abs(eps[1].jump_m - 558.7) < 1e-6 and abs(eps[2].jump_m - 1906.9) < 1e-6, (eps[1].jump_m, eps[2].jump_m)
    res = pair_clip(_clip(rows))
    assert len(res.episodes) == 3 and res.coverage["episodes"] == 3
    by = {p.i: p for p in res.pairs}
    assert [by[i].episode for i in (7, 8, 15, 16, 23)] == [0, 1, 1, 2, 2]
    for i in (8, 16):  # first row after a respawn: its stamp precedes the episode, so nothing may blend the two episodes
        p = by[i]
        assert p.how == "unstamped" and p.pos == rows[i]["ego"]["pos"] and p.pose_shift_m is None, (i, p.how, p.pos)
    for i in range(8, 16):  # every pose of episode 1 is at or past its first row: nothing from before the cut
        assert by[i].pos[0] >= rows[8]["ego"]["pos"][0] - 1e-6, (i, by[i].pos)
    one = detect_episodes(_respawn_drive([558.7]))
    assert len(one) == 2
    print("episodes: two respawns -> 3 episodes, jump sizes recorded, no pose blended across a cut OK")


def check_respawn_threshold() -> None:
    from python.raster import pair
    from python.raster.pair import detect_episodes

    def with_step(step_m: float, dt_s: float):
        """Four ordinary rows, then one ``step_m`` metres on after ``dt_s`` seconds of row time."""
        rows = _drive(4)
        later = _row(4, x0=rows[3]["ego"]["pos"][0] + step_m, t0=rows[3]["t"] + dt_s, pc0=rows[3]["ego"]["pc_before"] + 0.005 + dt_s, k=0)
        return rows + [later]

    assert pair.JUMP_BASE_M == 30.0 and pair.JUMP_SPEED_MPS == 70.0 and pair.JUMP_DT_CAP_S == 1.0
    # real clips: the largest ordinary step is 7.0 m in 0.14 s; the smallest respawn is 558.7 m
    assert len(detect_episodes(with_step(7.0, 0.3))) == 1
    assert len(detect_episodes(with_step(36.0, 0.1))) == 1, "36 m in 0.1 s is under 30 + 70 * 0.1 = 37 m"
    assert len(detect_episodes(with_step(60.0, 0.1))) == 2
    assert len(detect_episodes(with_step(90.0, 5.0))) == 1, "after a long gap the allowance caps at 30 + 70 * 1 = 100 m"
    assert len(detect_episodes(with_step(120.0, 5.0))) == 2
    rows = _drive(6)
    for r in rows[3:]:
        r["segment"] = "m#1"
    eps = detect_episodes(rows)
    assert [(e.i0, e.i1, e.start_reason) for e in eps] == [(0, 2, "start"), (3, 5, "segment")], eps
    # the logged respawn (cuts.jsonl action=respawn at the last row before the jump) is cross-checked, not required
    rows = _respawn_drive([558.7, 1906.9])
    res = pair.pair_clip(_clip(rows, cuts=[{"kind": "impact", "reason": "impact_respawn", "i": 7, "action": "respawn"}]))
    assert [e.logged for e in res.episodes] == [None, True, False], [e.logged for e in res.episodes]
    assert res.coverage["respawn_jumps"] == 2 and res.coverage["respawns_logged"] == 1, res.coverage
    print("episodes: threshold 30 m + 70 m/s * min(dt, 1 s) (ordinary max 7 m; respawns 559 / 1907 m); segment change splits; log cross-check OK")


# ----------------------------------------------------------------------------------------- coverage
def _paint():
    from python.raster.pair import PaintIndex

    decals = [
        {"material": "line_white", "nodes": [[0.0, 3.0, 100.0, 0.2], [400.0, 3.0, 100.0, 0.2]]},
        {"material": "line_yellowblack", "nodes": [[200.0, -3.0, 100.0, 0.2], [260.0, -3.0, 100.0, 0.2]]},
        {"material": "road_asphalt", "nodes": [[0.0, 0.0, 100.0, 5.0], [9000.0, 0.0, 100.0, 5.0]]},  # not paint
    ]
    return PaintIndex.from_decals(decals)


def check_coverage_table() -> None:
    from python.raster.pair import coverage_markdown, coverage_table, pair_clip, write_coverage

    rows = _drive(30, cams=("main", "wide"), offset=0.15)
    rows[5]["traffic"] = [{"id": 1}]
    rows[6]["traffic"] = [{"id": 1}]
    rows[7]["traffic"] = []  # an empty list is not a traffic row
    rows[10]["cams"].pop("wide")
    gt = [_gt(i, rows[i]["t"], five=(i < 20)) for i in range(30)]
    res = pair_clip(_clip(rows, gt, name="clip_a", quality="pretrain_only"), paint=_paint())
    c = res.coverage
    assert c["clip"] == "clip_a" and c["quality"] == "pretrain_only"
    assert c["rows"] == 30 and abs(c["span_s"] - 2.9) < 1e-6, (c["rows"], c["span_s"])
    assert c["cams"] == ["main", "wide"] and c["pairs"] == 59 and c["missing_cam_rows"] == 1, c
    assert c["traffic_rows"] == 2 and c["lane5_valid"] == 20 and c["gt_rows"] == 30
    assert c["paint_60m"] == 30, "the white line is within 3 m of every row"
    assert c["double_yellow_60m"] == 0, "the double-yellow band starts at x=200; the car stays under x=29"
    assert c["how"]["stamped"] + c["how"]["unstamped"] + c["how"].get("no_pose", 0) == 59
    assert c["how"]["unstamped"] >= 2 and c["pose_shift_m"]["n"] == c["how"]["stamped"]
    assert abs(c["pose_shift_m"]["p50"] - 1.5) < 1e-6 and abs(c["pose_shift_m"]["max"] - 1.5) < 1e-6
    far = _drive(8, x0=170.0)  # starts 30 m before the band: the band is within 60 m of every row
    far_res = pair_clip(_clip(far, name="clip_b"), paint=_paint())
    assert far_res.coverage["double_yellow_60m"] == 8 and far_res.coverage["paint_60m"] == 8, far_res.coverage
    nopaint = pair_clip(_clip(far, name="clip_c"))
    assert nopaint.coverage["paint_60m"] is None and nopaint.coverage["double_yellow_60m"] is None
    table = coverage_table([res, far_res])
    assert [r["clip"] for r in table] == ["clip_a", "clip_b", "TOTAL"], [r["clip"] for r in table]
    assert table[-1]["rows"] == 38 and table[-1]["traffic_rows"] == 2 and table[-1]["episodes"] == 2
    md = coverage_markdown(table)
    lines = md.strip().splitlines()
    header = [h.strip() for h in lines[0].strip("|").split("|")]
    assert header[:4] == ["clip", "rows", "span s", "cams"], header
    for col in ("episodes", "ego-lane @5 m", "paint <=60 m", "double-yellow <=60 m", "traffic rows", "stamped", "unstamped",
                "shift p50/p95/max m", "QC tag"):
        assert col in header, (col, header)
    assert lines[1].startswith("|---") and len(lines) == 2 + 3 and lines[-1].startswith("| TOTAL"), md
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_coverage(table, Path(tmp) / "out")
        assert sorted(p.name for p in paths) == ["coverage.json", "coverage.md"], paths
        back = json.loads((Path(tmp) / "out" / "coverage.json").read_text(encoding="utf-8"))
        assert back == json.loads(json.dumps(table)), "coverage.json must round-trip"
        assert (Path(tmp) / "out" / "coverage.md").read_text(encoding="utf-8") == md
    print("coverage: counts, paint / double-yellow @60 m, shift stats, markdown + json table, TOTAL row OK")


# ----------------------------------------------------------------------------------------- edges
def check_missing_cam_row() -> None:
    from python.raster.pair import pair_clip

    rows = _drive(6, cams=("main", "wide"))
    rows[3]["cams"].pop("wide")
    rows[3]["cams"].pop("wide_depth")
    rows[4]["cams"]["wide"] = None  # a null cam entry is missing too
    res = pair_clip(_clip(rows))
    keys = {(p.i, p.cam) for p in res.pairs}
    assert (3, "wide") not in keys and (4, "wide") not in keys and (3, "main") in keys and len(keys) == 10, sorted(keys)
    assert res.missing == [(3, "wide"), (4, "wide")], res.missing
    assert res.coverage["missing_cam_rows"] == 2
    only = pair_clip(_clip(rows), cams=("main", "rear"))
    assert {p.cam for p in only.pairs} == {"main"} and len(only.missing) == 6 and only.coverage["cams"] == ["main", "rear"]
    print("edge: a missing or null cam row makes no pair, is listed and counted; other cams still pair OK")


def check_duplicate_keys() -> None:
    from python.raster.pair import DuplicateKeyError, pair_clip

    rows = _drive(5)
    rows.append(_row(2))
    try:
        pair_clip(_clip(rows, name="clip_dup"))
    except DuplicateKeyError as exc:
        assert "clip_dup" in str(exc) and "i=2" in str(exc), str(exc)
    else:
        raise AssertionError("a duplicate (clip, i) must raise, not pick one")
    rows = _drive(5)
    try:
        pair_clip(_clip(rows, [_gt(1, 1.0), _gt(1, 2.0)], name="clip_dupgt"))
    except DuplicateKeyError as exc:
        assert "gt" in str(exc) and "i=1" in str(exc), str(exc)
    else:
        raise AssertionError("a duplicate gt i must raise")
    bad = _drive(3)
    bad[1].pop("i")
    try:
        pair_clip(_clip(bad))
    except ValueError:
        pass
    else:
        raise AssertionError("a row with no i must raise")
    rows = _drive(5)
    rows.reverse()  # unsorted input is fine: pairs come out in i order
    assert [p.i for p in pair_clip(_clip(rows)).pairs] == [0, 1, 2, 3, 4]
    print("edge: duplicate state i / gt i raise DuplicateKeyError naming the key; a row without i raises; order-free OK")


def check_empty_and_tiny_clip() -> None:
    from python.raster.pair import coverage_markdown, coverage_table, pair_clip

    res = pair_clip(_clip([], name="clip_empty"))
    assert res.pairs == [] and res.episodes == [] and res.missing == []
    c = res.coverage
    assert c["rows"] == 0 and c["pairs"] == 0 and c["episodes"] == 0 and c["span_s"] == 0.0, c
    assert c["pose_shift_m"] == {"n": 0, "p50": None, "p95": None, "max": None}, c["pose_shift_m"]
    md = coverage_markdown(coverage_table([res]))
    assert "clip_empty" in md and "TOTAL" in md
    assert coverage_table([])[-1]["rows"] == 0
    one = pair_clip(_clip(_drive(1), name="clip_one"))
    assert len(one.episodes) == 1 and len(one.pairs) == 1 and one.pairs[0].how == "unstamped" and one.coverage["span_s"] == 0.0
    print("edge: empty clip -> zero pairs / episodes and a renderable table; a one-row clip is one unstamped episode OK")


def _write_clip(root: Path, rows, gt_lines, cuts=None, tags=None) -> Path:
    root.mkdir(parents=True)
    (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (root / "gt.jsonl").write_text("".join(gt_lines), encoding="utf-8")
    if cuts is not None:
        (root / "cuts.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cuts), encoding="utf-8")
    if tags is not None:
        (root / "clip_tags.json").write_text(json.dumps(tags), encoding="utf-8")
    return root


def check_load_clip() -> None:
    from python.raster.pair import load_clip, pair_clip

    with tempfile.TemporaryDirectory() as tmp:
        rows = _drive(6)
        gt_lines = [json.dumps(_gt(i, rows[i]["t"])).replace("null", "NaN") + "\n" for i in range(6)]  # recorder writes bare NaN
        assert "NaN" in gt_lines[0]
        root = _write_clip(Path(tmp) / "clip_026_long", rows, gt_lines,
                           cuts=[{"kind": "impact", "i": 3, "action": "respawn"}], tags={"quality": "pretrain_only"})
        data = load_clip(root)
        assert data.name == "clip_026_long" and data.quality == "pretrain_only" and len(data.state) == 6 and len(data.gt) == 6
        assert data.cuts and data.cuts[0]["i"] == 3
        res = pair_clip(data)
        assert res.coverage["gt_rows"] == 6 and res.coverage["lane5_valid"] == 6
        bare = _write_clip(Path(tmp) / "clip_bare", rows, [])
        d2 = load_clip(bare)
        assert d2.gt == [] and d2.cuts == [] and d2.quality is None
        empty = _write_clip(Path(tmp) / "clip_empty", [], [])
        assert pair_clip(load_clip(empty)).pairs == []
        try:
            load_clip(Path(tmp) / "nowhere")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a clip folder without state.jsonl must raise")
    print("load_clip: state/gt (bare NaN) / cuts / tags read; optional files optional; empty and missing handled OK")


def check_no_sim_dependency() -> None:
    import importlib

    pair = importlib.import_module("python.raster.pair")
    src = Path(pair.__file__).read_text(encoding="utf-8")
    assert "raster.sim" not in src and "import sim" not in src and "from . import sim" not in src
    assert "python.raster.sim" not in sys.modules, "importing pair must not import raster.sim"
    for banned in ("python.run_vision", "python.perception", "python.planning", "python.control", "python.runtime"):
        assert banned not in src, f"pair.py must stay offline: {banned}"
    print("deps: pair.py does not import raster.sim or any runtime module OK")


def check_real_clips() -> None:
    base = Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1")
    if not base.is_dir():
        print("real clips: SKIP (no /data/gvd_iqu45_copy on this machine)")
        return
    from python.raster.pair import load_clip, pair_clip

    want = {  # lane5 and traffic rows are the measured values in gvd-argus-raster-spec.md
        "clip_001_rain": (304, 138, 81), "clip_006_merge": (368, 215, 0), "clip_007_faded_paint": (180, 35, 59),
        "clip_008_heavy_traffic": (277, 241, 91), "clip_011_cut_in": (200, 200, 66), "clip_015_night": (248, 43, 72),
        "clip_017_fog": (291, 138, 96), "clip_026_long": (1712, 726, 534),
    }
    seen = 0
    for short, (rows, lane5, traffic) in want.items():
        dirs = sorted(base.glob(short + "_*"))
        assert len(dirs) == 1, (short, dirs)
        res = pair_clip(load_clip(dirs[0]))
        c = res.coverage
        assert (c["rows"], c["lane5_valid"], c["traffic_rows"]) == (rows, lane5, traffic), (short, c["rows"], c["lane5_valid"], c["traffic_rows"])
        assert c["episodes"] == (3 if short == "clip_026_long" else 1), (short, c["episodes"])
        assert c["pairs"] >= rows, short
        seen += 1
    r26 = pair_clip(load_clip(next(base.glob("clip_026_long_*"))))
    assert [(e.i0, e.i1) for e in r26.episodes] == [(0, 980), (981, 1246), (1247, 1711)], r26.episodes
    assert abs(r26.episodes[1].jump_m - 558.7) < 0.5 and abs(r26.episodes[2].jump_m - 1906.9) < 0.5
    assert [e.logged for e in r26.episodes] == [None, True, True], "both jumps are logged as respawns in cuts.jsonl"
    print(f"real clips: {seen} clips match the spec's rows / ego-lane / traffic counts; clip_026 -> 3 episodes at i=981, 1247 OK")


CHECKS = [
    check_join_keys,
    check_stamp_pose_not_row_pose,
    check_wide_offset_and_unstamped,
    check_respawn_split_two,
    check_respawn_threshold,
    check_coverage_table,
    check_missing_cam_row,
    check_duplicate_keys,
    check_empty_and_tiny_clip,
    check_load_clip,
    check_no_sim_dependency,
    check_real_clips,
]


def main() -> None:
    failed = []
    for check in CHECKS:
        try:
            check()
        except Exception as exc:  # run the rest: the list of failures is the point on an older tree
            failed.append(check.__name__)
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
            traceback.print_exc(limit=3, file=sys.stdout)
    if failed:
        print(f"test_raster_pair: {len(failed)} FAILED: {', '.join(failed)}")
        sys.exit(1)
    print("test_raster_pair: all OK")


if __name__ == "__main__":
    main()
