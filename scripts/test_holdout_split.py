#!/usr/bin/env python3
"""Offline CPU checks for the whole-clip holdout split (``python.train.holdout_split``).

Spec: /workspace/shared-cache/gvd-holdout-split-spec.md (the 12-04 split left 1247 of
clip_026's 1712 rows in train, and 14.2% of the held-out tail sat within 5 m of other
clips' train rows).

H1  Whole clips: train and eval are disjoint index sets and no clip appears in both.
H2  Buffer: no kept train row is within ``buffer_m`` of any eval row (same map); a train
    row inside it is dropped, counted, and never moved to eval.
H3  Holdout clips are held out whole: every finite-pose row of a holdout clip is eval.
H4  NaN / missing / non-finite pose rows go to ``excluded`` (never train); so do rows
    without a clip id.
H5  Deterministic: same input, same split; reordering the input does not change which
    rows land where.
H6  Report: per-clip counts, dropped-by-buffer, min train<->eval distance; written next
    to the split by ``write_split``.
H7  Defaults: {clip_026_long, clip_015_night}, configurable; an unknown holdout clip
    raises (a typo must not silently give an empty holdout).
H8  Property test (derandomized hypothesis, dev-only dep): H1-H4 on random rows.
H9  Flag: ``split_tagged_rows`` keeps the old split unless ``holdout_clips`` is given;
    ``train_scene --holdout-clips`` is read by --exp-distill-feats and refused elsewhere.
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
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

from python.train import holdout_split as H  # noqa: E402

NAN = float("nan")


def _row(clip: str, i: int, x, y, map_: str = "west_coast_usa") -> dict:
    return {
        "i": i,
        "source": f"src_{clip}",
        "source_root": f"/data/clips/{clip}_{map_}",
        "map": map_,
        "ego": {"pos": [x, y, 100.0]},
    }


def _keys(rows, idx):
    return {(rows[k]["source"], rows[k]["i"]) for k in idx}


def _clips(rows, idx):
    return {H.clip_label(rows[k]) for k in idx}


def _world() -> list[dict]:
    """026 (holdout) runs x 0..99; 001 overlaps its first half; 007 is 500 m away; 015 night (holdout)."""
    rows = []
    for n in range(100):
        rows.append(_row("clip_026_long", n, float(n), 0.0))
    for n in range(100):  # 001: 3 m beside 026 for x<50, then far away
        rows.append(_row("clip_001_rain", n, float(n) if n < 50 else 1000.0 + n, 3.0))
    for n in range(50):
        rows.append(_row("clip_007_faded_paint", n, 500.0 + n, 500.0))
    for n in range(20):
        rows.append(_row("clip_015_night", n, 2000.0 + n, 0.0))
    return rows


def check_whole_clips_and_buffer() -> None:
    rows = _world()
    res = H.split_by_clip(rows, ("clip_026_long", "clip_015_night"), buffer_m=10.0)
    tr, ev = set(res.train), set(res.eval)
    assert tr.isdisjoint(ev) and tr.isdisjoint(res.excluded) and ev.isdisjoint(res.excluded)
    assert _clips(rows, tr).isdisjoint(_clips(rows, ev)), "a clip is in both train and eval"
    assert _clips(rows, ev) == {"clip_026_long", "clip_015_night"}
    assert len(ev) == 120, len(ev)  # whole clips, every row
    # 001 rows at x<50 are 3 m from 026 -> dropped; those at x in [50, 60) are 3..13 m (x=50..., 026 ends at 99)
    assert res.dropped_buffer, "overlapping train rows must be dropped"
    for k in res.dropped_buffer:
        assert H.clip_label(rows[k]) == "clip_001_rain" and k not in ev and k not in tr
    # nothing near 026 may remain in train
    for k in res.train:
        for e in res.eval:
            d = math.dist(rows[k]["ego"]["pos"][:2], rows[e]["ego"]["pos"][:2])
            assert d > 10.0, (k, e, d)
    # 001 rows 50..99 sit at x=1050+ (far); 001 rows 0..49 at (n, 3) are 3 m from 026 -> dropped; exactly 50 dropped
    assert len(res.dropped_buffer) == 50, len(res.dropped_buffer)
    assert len(tr) == 50 + 50, len(tr)  # 001's far half + all 007
    print("whole clips + buffer: disjoint, 50 overlapping train rows dropped, none moved to eval OK")


def check_buffer_edge_and_maps() -> None:
    # boundary: d == buffer is inside the buffer (dropped); d just above is kept
    rows = [_row("clip_026_long", 0, 0.0, 0.0), _row("clip_001_rain", 0, 10.0, 0.0), _row("clip_001_rain", 1, 10.001, 0.0)]
    res = H.split_by_clip(rows, ("clip_026_long",), buffer_m=10.0)
    assert res.dropped_buffer == [1] and res.train == [2] and res.eval == [0], res
    # other map: same xy, never dropped
    rows = [_row("clip_026_long", 0, 0.0, 0.0), _row("clip_001_rain", 0, 0.0, 0.0, map_="italy")]
    res = H.split_by_clip(rows, ("clip_026_long",), buffer_m=10.0)
    assert res.train == [1] and not res.dropped_buffer, res
    # unknown map on a train row is compared with every eval row (conservative)
    r = _row("clip_001_rain", 0, 1.0, 0.0)
    r["map"] = None
    rows = [_row("clip_026_long", 0, 0.0, 0.0), r]
    res = H.split_by_clip(rows, ("clip_026_long",), buffer_m=10.0)
    assert res.dropped_buffer == [1], res
    # buffer 0: only an exactly coincident row is dropped
    rows = [_row("clip_026_long", 0, 0.0, 0.0), _row("clip_001_rain", 0, 0.0, 0.0), _row("clip_001_rain", 1, 0.5, 0.0)]
    res = H.split_by_clip(rows, ("clip_026_long",), buffer_m=0.0)
    assert res.dropped_buffer == [1] and res.train == [2], res
    for bad in (-1.0, NAN, float("inf")):
        try:
            H.split_by_clip(rows, ("clip_026_long",), buffer_m=bad)
        except ValueError:
            continue
        raise AssertionError(f"buffer_m={bad} must raise")
    print("buffer edge (<= is inside), other map kept, unknown map conservative, bad buffer raises OK")


def check_nan_and_missing_pose() -> None:
    rows = [
        _row("clip_026_long", 0, 0.0, 0.0),
        _row("clip_026_long", 1, NAN, 0.0),                 # holdout clip, NaN pose -> excluded, not eval
        _row("clip_001_rain", 0, 500.0, 500.0),
        _row("clip_001_rain", 1, NAN, NAN),                 # NaN -> excluded, never train
        _row("clip_001_rain", 2, float("inf"), 0.0),        # inf -> excluded
        _row("clip_001_rain", 3, 600.0, 600.0),
    ]
    miss = _row("clip_001_rain", 4, 0.0, 0.0)
    del miss["ego"]
    rows.append(miss)
    short = _row("clip_001_rain", 5, 0.0, 0.0)
    short["ego"] = {"pos": [1.0]}
    rows.append(short)
    none_pos = _row("clip_001_rain", 6, 0.0, 0.0)
    none_pos["ego"] = {"pos": None}
    rows.append(none_pos)
    noclip = {"i": 9, "ego": {"pos": [900.0, 900.0, 0.0]}}  # no clip id at all
    rows.append(noclip)
    res = H.split_by_clip(rows, ("clip_026_long",), buffer_m=10.0)
    assert res.eval == [0], res.eval
    assert res.train == [2, 5], res.train  # clip_001 i=0 and i=3
    assert set(res.excluded) == {1, 3, 4, 6, 7, 8, 9}, res.excluded
    assert not set(res.excluded) & set(res.train)
    rep = res.report
    assert rep["excluded"] == 7 and rep["excluded_by_reason"]["no_pose"] == 6 and rep["excluded_by_reason"]["no_clip"] == 1, rep
    print("NaN / inf / missing / short pose and clip-less rows -> excluded, never train or eval OK")


def check_empty_and_unknown() -> None:
    res = H.split_by_clip([], ("clip_026_long",), buffer_m=10.0)
    assert res.train == res.eval == res.excluded == [] and res.report["min_train_eval_dist_m"] is None
    # holdout clip absent from non-empty input is an error
    try:
        H.split_by_clip([_row("clip_001_rain", 0, 0.0, 0.0)], ("clip_026_long",), buffer_m=10.0)
    except ValueError as exc:
        assert "clip_026_long" in str(exc)
    else:
        raise AssertionError("unknown holdout clip must raise")
    # empty holdout set: everything finite is train, nothing dropped, no distance
    rows = [_row("clip_001_rain", 0, 0.0, 0.0), _row("clip_001_rain", 1, NAN, 0.0)]
    res = H.split_by_clip(rows, (), buffer_m=10.0)
    assert res.train == [0] and res.eval == [] and res.excluded == [1] and not res.dropped_buffer, res
    assert res.report["min_train_eval_dist_m"] is None
    # a holdout clip with only NaN poses: nothing in eval, no crash
    res = H.split_by_clip([_row("clip_026_long", 0, NAN, NAN), _row("clip_001_rain", 0, 0.0, 0.0)], ("clip_026_long",))
    assert res.eval == [] and res.train == [1] and res.excluded == [0], res
    print("empty input, unknown holdout clip raises, empty holdout set, all-NaN holdout clip OK")


def check_deterministic_and_order_invariant() -> None:
    rows = _world()
    a = H.split_by_clip(rows, ("clip_026_long", "clip_015_night"), buffer_m=10.0)
    b = H.split_by_clip(list(rows), ("clip_026_long", "clip_015_night"), buffer_m=10.0)
    assert (a.train, a.eval, a.excluded, a.dropped_buffer, a.report) == (b.train, b.eval, b.excluded, b.dropped_buffer, b.report)
    shuffled = list(rows)
    random.Random(7).shuffle(shuffled)
    c = H.split_by_clip(shuffled, ("clip_026_long", "clip_015_night"), buffer_m=10.0)
    assert _keys(shuffled, c.train) == _keys(rows, a.train)
    assert _keys(shuffled, c.eval) == _keys(rows, a.eval)
    assert _keys(shuffled, c.dropped_buffer) == _keys(rows, a.dropped_buffer)
    # holdout-clip order does not matter
    d = H.split_by_clip(rows, ("clip_015_night", "clip_026_long"), buffer_m=10.0)
    assert (d.train, d.eval) == (a.train, a.eval)
    # no input mutation
    assert rows == _world()
    print("deterministic; row order and holdout-clip order do not change the split; input not mutated OK")


def check_report_and_files() -> None:
    rows = _world()
    res = H.split_by_clip(rows, ("clip_026_long", "clip_015_night"), buffer_m=10.0)
    rep = res.report
    pc = rep["per_clip"]
    assert pc["clip_026_long"] == {"role": "holdout", "rows": 100, "train": 0, "eval": 100, "dropped_buffer": 0, "excluded": 0}, pc
    assert pc["clip_001_rain"]["dropped_buffer"] == 50 and pc["clip_001_rain"]["train"] == 50 and pc["clip_001_rain"]["role"] == "train"
    assert rep["dropped_buffer"] == 50 and rep["buffer_m"] == 10.0 and rep["holdout_clips"] == ["clip_015_night", "clip_026_long"]
    assert rep["rows"] == len(rows) and rep["train"] + rep["eval"] + rep["dropped_buffer"] + rep["excluded"] == len(rows)
    dmin = rep["min_train_eval_dist_m"]
    assert dmin is not None and dmin > 10.0, dmin
    # raw (pre-buffer) minimum is the 3 m overlap
    assert abs(rep["min_train_eval_dist_before_buffer_m"] - 3.0) < 1e-9, rep
    with tempfile.TemporaryDirectory() as td:
        paths = H.write_split(res, rows, td)
        assert Path(paths["split"]).parent == Path(paths["report"]).parent == Path(td)
        split = json.loads(Path(paths["split"]).read_text(encoding="utf-8"))
        assert len(split["train"]) == len(res.train) and len(split["eval"]) == len(res.eval)
        assert {tuple(k) for k in split["eval"]} == _keys(rows, res.eval)
        assert json.loads(Path(paths["report"]).read_text(encoding="utf-8")) == json.loads(json.dumps(rep))
    print("report: per-clip counts, dropped, min distance (10.0+ after buffer, 3.0 before); files written OK")


def check_defaults_and_config() -> None:
    assert H.DEFAULT_HOLDOUT_CLIPS == ("clip_026_long", "clip_015_night")
    assert H.DEFAULT_BUFFER_M == 10.0
    rows = _world()
    res = H.split_by_clip(rows)
    assert _clips(rows, res.eval) == {"clip_026_long", "clip_015_night"}
    res = H.split_by_clip(rows, ("clip_007_faded_paint",), buffer_m=5.0)
    assert _clips(rows, res.eval) == {"clip_007_faded_paint"} and res.report["buffer_m"] == 5.0
    # label from dir name: map suffix stripped, full dir name also accepted
    r = _row("clip_026_long", 0, 0.0, 0.0)
    assert H.clip_label(r) == "clip_026_long"
    assert H.clip_label({"clip": "clip_9_x"}) == "clip_9_x"
    res = H.split_by_clip([r, _row("clip_001_rain", 0, 99.0, 0.0)], ("clip_026_long_west_coast_usa",))
    assert res.eval == [0]
    print("defaults {clip_026_long, clip_015_night} buffer 10; configurable; labels normalised OK")


def _rand_rows(seed_rows) -> list[dict]:
    rows = []
    for n, (c, x, y, bad) in enumerate(seed_rows):
        rows.append(_row(f"clip_{c:03d}_t", n, NAN if bad else x, y))
    return rows


def _prop_check(rows, hold_ids, buffer_m) -> None:
    holdout = tuple(f"clip_{c:03d}_t" for c in hold_ids)
    present = {H.clip_label(r) for r in rows}
    holdout = tuple(h for h in holdout if h in present)
    res = H.split_by_clip(rows, holdout, buffer_m=buffer_m)
    tr, ev, ex, dr = set(res.train), set(res.eval), set(res.excluded), set(res.dropped_buffer)
    assert tr | ev | ex | dr == set(range(len(rows)))
    assert len(tr) + len(ev) + len(ex) + len(dr) == len(rows)
    assert _clips(rows, tr).isdisjoint(_clips(rows, ev))
    for k in ev:
        assert H.clip_label(rows[k]) in holdout
    for k in tr:
        assert H.clip_label(rows[k]) not in holdout and math.isfinite(rows[k]["ego"]["pos"][0])
        for e in ev:
            assert math.dist(rows[k]["ego"]["pos"][:2], rows[e]["ego"]["pos"][:2]) > buffer_m
    for k in dr:  # each drop is justified
        assert any(math.dist(rows[k]["ego"]["pos"][:2], rows[e]["ego"]["pos"][:2]) <= buffer_m for e in ev)
    for k, r in enumerate(rows):
        if not math.isfinite(r["ego"]["pos"][0]):
            assert k in ex


def check_hypothesis_props() -> None:
    if given is None:
        import os

        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            raise SystemExit("FAIL hypothesis_properties: hypothesis is not installed under CI.")
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    row = st.tuples(st.integers(0, 4), st.floats(-60, 60), st.floats(-60, 60), st.booleans())

    @settings(max_examples=200, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(st.lists(row, max_size=60), st.lists(st.integers(0, 4), max_size=3),
           st.floats(0, 40, allow_nan=False))
    def prop(seed_rows, hold_ids, buffer_m):
        _prop_check(_rand_rows(seed_rows), hold_ids, buffer_m)

    prop()
    print("hypothesis (derandomized, 200 examples): disjoint, whole-clip, buffer, NaN->excluded OK")


def check_flag_on_split_tagged_rows() -> None:
    from python.train.exp_distill import split_tagged_rows

    rows = []
    for clip, n in (("clip_026_long", 60), ("clip_001_rain", 60)):
        for k in range(n):
            r = _row(clip, k, float(k) * 2.0 + (0.0 if clip == "clip_026_long" else 5000.0), 0.0)
            r["t"] = 1000.0 + k * 0.2
            rows.append(r)
    meta = {"multi": True, "holdout_key": "src_clip_026_long"}
    old = split_tagged_rows(list(rows), meta, holdout_blocks=1)
    same = split_tagged_rows(list(rows), meta, holdout_blocks=1, holdout_clips=None)
    assert [r["i"] for r in old[0]] == [r["i"] for r in same[0]] and [r["i"] for r in old[1]] == [r["i"] for r in same[1]]
    assert any(r["source"] == "src_clip_026_long" for r in old[0]), "old split keeps 026 prefix in train (the leak)"
    tr, ho = split_tagged_rows(list(rows), meta, holdout_blocks=1, holdout_clips=("clip_026_long",), buffer_m=10.0)
    assert {r["source"] for r in ho} == {"src_clip_026_long"} and len(ho) == 60
    assert {r["source"] for r in tr} == {"src_clip_001_rain"} and len(tr) == 60
    assert all(r["kind"] == "train" for r in tr) and all(r["kind"] == "holdout" for r in ho)
    print("split_tagged_rows: default unchanged (026 prefix leaks into train); flag gives whole-clip holdout OK")


def check_cli_flag() -> None:
    import contextlib
    import io

    try:
        import torch  # noqa: F401
    except ImportError:
        skip_check("cli_flag", "torch not installed (train_scene imports it)")
        return
    from python.train import train_scene as T

    ns = T.build_parser().parse_args([])
    assert ns.holdout_clips == "" and ns.holdout_buffer_m == 10.0, (ns.holdout_clips, ns.holdout_buffer_m)
    ns = T.build_parser().parse_args(["--holdout-clips", "clip_026_long,clip_015_night", "--holdout-buffer-m", "7.5"])
    assert ns.holdout_clips == "clip_026_long,clip_015_night" and ns.holdout_buffer_m == 7.5
    # a path that does not read the flag refuses instead of silently using the old split
    with tempfile.TemporaryDirectory() as td:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                T.main(["--strips", td, "--holdout-clips", "clip_026_long"])
        except SystemExit as exc:
            assert exc.code == 2, exc.code
        else:
            raise AssertionError("--holdout-clips without --exp-distill-feats must exit 2")
        assert "only wired into --exp-distill-feats" in buf.getvalue(), buf.getvalue()
    print("cli: --holdout-clips default empty (old split), buffer 10.0; unwired path refuses with exit 2 OK")


CHECKS = [
    check_whole_clips_and_buffer,
    check_buffer_edge_and_maps,
    check_nan_and_missing_pose,
    check_empty_and_unknown,
    check_deterministic_and_order_invariant,
    check_report_and_files,
    check_defaults_and_config,
    check_hypothesis_props,
    check_flag_on_split_tagged_rows,
    check_cli_flag,
]


def main() -> None:
    for c in CHECKS:
        c()
    print("test_holdout_split: OK")


if __name__ == "__main__":
    main()


# Pytest entrypoints
def test_whole_clips_and_buffer() -> None:
    check_whole_clips_and_buffer()


def test_buffer_edge_and_maps() -> None:
    check_buffer_edge_and_maps()


def test_nan_and_missing_pose() -> None:
    check_nan_and_missing_pose()


def test_empty_and_unknown() -> None:
    check_empty_and_unknown()


def test_deterministic_and_order_invariant() -> None:
    check_deterministic_and_order_invariant()


def test_report_and_files() -> None:
    check_report_and_files()


def test_defaults_and_config() -> None:
    check_defaults_and_config()


def test_hypothesis_props() -> None:
    check_hypothesis_props()


def test_flag_on_split_tagged_rows() -> None:
    check_flag_on_split_tagged_rows()


def test_cli_flag() -> None:
    check_cli_flag()
