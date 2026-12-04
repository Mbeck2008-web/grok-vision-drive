#!/usr/bin/env python3
"""attach_ctl keys ctl rows by (recording id, frame index), not by frame index alone.

Two recordings that reuse frame numbers must not attach each other's steering
and mark it valid. A single-recording clip (no ``source``) stays on the
frame-index key and is unchanged. A missing recording id never falls back to
silent frame-only matching that could join the wrong clip: attach raises
``CtlDataError``.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def _row(i: int, *, source=None, session=None, steer: float, segment: str = "same_road",
         thr: float = 0.1, brk: float = 0.0) -> dict:
    row = {
        "i": int(i),
        "t": i / 10,
        "dt_s": None if i == 0 else 0.1,
        "segment": segment,
        "session": session,
        "ego": {"sim_t": i / 10, "speed_mps": 10.0, "yaw_rate": 0.0},
        "wheel": {"steer_ai": float(steer), "steer": 0.0},
        "pedals": {"throttle_ai": thr, "brake_ai": brk, "clutch_ai": None, "parkingbrake_ai": 0.0},
        "veh": {"reverse": 0},
        "cams": {"main": {"file": f"raw/main/{i:06d}.png", "t": i / 10}},
    }
    if source is not None:
        row["source"] = source
    return row


def _clip(source, steer: float, n: int = 60, session=None) -> list[dict]:
    sess = session if session is not None else source
    return [_row(i, source=source, session=sess, steer=steer) for i in range(n)]


def _h0(row: dict) -> tuple[float, float]:
    return float(row["ctl"][0, 0]), float(row["ctl_valid"][0, 0])


def check_two_root_shared_frame_index() -> None:
    """The 60-frame two-root probe: root B must keep its own steer, marked valid."""
    from python.train.ctl_targets import attach_ctl

    rows = _clip("A", -0.75) + _clip("B", 0.75)
    plan = [{"kind": "train", "rows": rows[60:]}, {"kind": "holdout", "rows": rows[:60]}]
    kept = [dict(r) for r in rows]
    attach_ctl(rows, kept, plan=plan)
    a20, b20 = kept[20], kept[80]
    a_h0, a_ok = _h0(a20)
    b_h0, b_ok = _h0(b20)
    assert a20["source"] == "A" and a20["i"] == 20
    assert b20["source"] == "B" and b20["i"] == 20
    assert a_ok == 1.0 and abs(a_h0 - (-0.75)) < 1e-6, (a_h0, a_ok)
    assert b_ok == 1.0 and abs(b_h0 - 0.75) < 1e-6, (b_h0, b_ok, "root B picked up root A's steer")
    wrong = sum(
        float(r["ctl_valid"][0, 0]) > 0 and abs(float(r["ctl"][0, 0]) - r["wheel"]["steer_ai"]) > 1e-3
        for r in kept
    )
    assert wrong == 0, f"wrong, valid h0 labels: {wrong}"
    # Every row in both roots keeps its own h0.
    for r in kept:
        h0, ok = _h0(r)
        assert ok == 1.0 and abs(h0 - r["wheel"]["steer_ai"]) < 1e-6, (r["source"], r["i"], h0, ok)
    print("two-root 60-frame probe: A h0=-0.75 valid, B h0=+0.75 valid, 0 swapped labels OK")


def check_single_recording_unchanged() -> None:
    """A single clip with no source key still keys by frame index; h0 is the row itself."""
    from python.train.ctl_targets import attach_ctl, build_ctl

    rows = _clip(None, 0.4, n=40, session="only")
    assert all("source" not in r for r in rows)
    kept = [dict(r) for r in rows]
    counts = attach_ctl(rows, kept)
    assert counts["rows"] == 40
    for r in kept:
        h0, ok = _h0(r)
        assert ok == 1.0 and abs(h0 - 0.4) < 1e-6, (r["i"], h0, ok)
        # Public target map still uses bare i when source is absent.
    targets, _ = build_ctl(rows, kept)
    assert all(isinstance(k, int) for k in targets), set(type(k) for k in targets)
    assert set(targets) == set(range(40))
    # Future labels stay inside this clip: row 0 h=1 is row 10's steer (same value here).
    assert float(kept[0]["ctl_valid"][0, 1]) == 1.0
    assert abs(float(kept[0]["ctl"][0, 1]) - 0.4) < 1e-6
    print("single-recording, no source: bare-i keys, every h0=0.4 valid OK")


def check_missing_source_refuses_frame_only_match() -> None:
    """Two clips, no source, shared i, different session: raise, never valid+wrong steer."""
    from python.train.ctl_targets import CtlDataError, attach_ctl

    rows = _clip(None, -0.5, n=20, session="clipA") + _clip(None, 0.5, n=20, session="clipB")
    assert all("source" not in r for r in rows)
    kept = [dict(r) for r in rows]
    try:
        attach_ctl(rows, kept)
    except CtlDataError as exc:
        msg = str(exc)
        assert "source" in msg.lower() or "frame-only" in msg.lower() or "ambiguous" in msg.lower(), msg
        # Must not have written a valid h0 from the other clip before raising.
        swapped = 0
        for r in kept:
            if "ctl" not in r or "ctl_valid" not in r:
                continue
            if float(r["ctl_valid"][0, 0]) > 0 and abs(float(r["ctl"][0, 0]) - r["wheel"]["steer_ai"]) > 1e-3:
                swapped += 1
        assert swapped == 0, f"raised but already attached {swapped} swapped valid labels"
        print(f"missing source, two sessions, shared i: CtlDataError ({msg}) OK")
        return
    # If it did not raise, it still must not silently attach the other clip.
    swapped = sum(
        "ctl_valid" in r and float(r["ctl_valid"][0, 0]) > 0
        and abs(float(r["ctl"][0, 0]) - r["wheel"]["steer_ai"]) > 1e-3
        for r in kept
    )
    raise AssertionError(
        f"missing source must raise CtlDataError or refuse the join; "
        f"got a silent attach with swapped={swapped}"
    )


def _hold_row(src, i: int, phase: int, n_sess=None) -> dict:
    """A row whose repeatL frame lands only on ``i % 3 == phase``, so two roots hold different sources."""
    row = _row(i, source=src, session=f"{src}:" if src else n_sess, steer=0.0)
    if i % 3 == phase:
        row["cams"]["repeatL"] = {"file": f"raw/repeatL/{i:06d}.png", "t": i / 10}
    return row


def _two_root_plan(n: int = 700):
    """Real combined plan: root A holds out its tail, root B is train-only; both reuse frames 0..n-1."""
    from python.train.strip_sources import combined_pass_plan

    a = [_hold_row("A", i, 0) for i in range(n)]
    b = [_hold_row("B", i, 1) for i in range(n)]
    rows = a + b
    plan = combined_pass_plan(rows, length=64, stride=32, blocks=1, holdout_key="A")
    return a, b, rows, plan


def check_cam_hold_plan_labels_keyed_by_source() -> None:
    """cam_hold.plan_labels: root A's holdout frames must not relabel root B's train frames of the same i."""
    from python.data.cam_hold import plan_labels, row_key
    from python.train.ctl_targets import _row_id

    a, b, rows, plan = _two_root_plan()
    assert all(row_key(r) == _row_id(r) for r in rows), "cam_hold.row_key must be ctl_targets._row_id's rule"
    assert row_key({"i": 3}) == 3 and row_key({"i": 3, "source": ""}) == 3 and row_key({"i": 3, "source": "A"}) == ("A", 3)
    labels = plan_labels(plan)
    want = {}
    for item in plan:
        lab = "holdout" if item["kind"] == "holdout" else "train"
        for r in item["rows"]:
            want.setdefault(row_key(r), set()).add(lab)
    bad = [k for k, labs in want.items() if ("holdout" if str(labels.get(k, "")).startswith("hold") else "train") not in labs]
    assert not bad, f"{len(bad)} rows carry the other root's label, first {bad[:3]}"
    assert len(labels) == len(want) > 700, (len(labels), len(want))
    print(f"plan_labels: {len(labels)} (source, i) labels, 0 cross-root relabels OK")


def check_annotate_hold_two_root_matches_per_root() -> None:
    """annotate_hold on both roots == hold_plan run on each root alone (no table overwrite across roots)."""
    from python.data.cam_hold import annotate_hold, hold_plan, plan_labels

    a, b, rows, plan = _two_root_plan()
    out = [dict(r) for r in rows]
    annotate_hold(rows, out, plan)
    for src, root in (("A", a), ("B", b)):
        sub = [dict(it, rows=[r for r in it["rows"] if r["source"] == src]) for it in plan]
        truth = hold_plan(root, plan_labels([it for it in sub if it["rows"]]))
        wrong = [r["i"] for r in out if r["source"] == src and r["i"] in truth
                 and r["cam_hold"]["repeatL"] != truth[r["i"]]["repeatL"]]
        assert not wrong, f"root {src}: {len(wrong)} rows got another root's hold source, first i={wrong[:3]}"
    print("annotate_hold: both roots equal their single-root hold plan OK")


def check_hold_refuses_frame_only_collision_across_sessions() -> None:
    """No source, two sessions sharing i: refuse rather than join by frame index alone."""
    from python.data.cam_hold import hold_plan

    rows = [_hold_row(None, i, 0, n_sess="clipA") for i in range(20)] + [_hold_row(None, i, 1, n_sess="clipB") for i in range(20)]
    try:
        hold_plan(rows)
    except ValueError as exc:
        assert "ambiguous" in str(exc) and "source" in str(exc), exc
        print(f"hold_plan, no source, two sessions, shared i: ValueError ({exc}) OK")
        return
    raise AssertionError("hold_plan must refuse a frame-only collision across sessions")


def check_b1_train_rows_two_root() -> None:
    """The B1 train rows are exactly the plan's train rows: root A's holdout frames never join root B's train id."""
    from python.data.cam_hold import row_key
    from python.train.ctl_targets import plan_train_rows

    a, b, rows, plan = _two_root_plan()
    got = {row_key(r) for r in plan_train_rows(rows, plan)}
    true_train = {row_key(r) for item in plan if item["kind"] != "holdout" for r in item["rows"]}
    true_hold = {row_key(r) for item in plan if item["kind"] == "holdout" for r in item["rows"]} - true_train
    assert true_hold, "probe needs holdout-only rows"
    assert got == true_train, (len(got), len(true_train))
    assert not (got & true_hold), f"{len(got & true_hold)} holdout rows leaked into the B1 train rows"
    print(f"b1 train rows: {len(got)} (source, i) keys, 0 holdout rows leaked OK")


def check_mask_files_stay_per_root() -> None:
    """event_mask._row_id is bare i by design: mask files are applied inside one source_root only."""
    import json
    import tempfile

    from python.train.event_mask import apply_mask_files_multi

    tmp = Path(tempfile.mkdtemp())
    for src in ("A", "B"):
        (tmp / src).mkdir()
    (tmp / "A" / "ids.jsonl").write_text("\n".join(json.dumps({"i": i}) for i in (20, 21)))
    rows = []
    for src in ("A", "B"):
        for i in range(60):
            r = _row(i, source=src, session=f"{src}:", steer=0.0)
            r["source_root"] = str(tmp / src)
            rows.append(r)
    kept, _sources = apply_mask_files_multi([tmp / "A", tmp / "B"], rows, "ids.jsonl")
    left = {(r["source"], r["i"]) for r in kept}
    assert ("A", 20) not in left and ("A", 21) not in left
    assert ("B", 20) in left and ("B", 21) in left, "a mask file of root A dropped root B's frame with the same i"
    assert len(kept) == 118
    print("mask files: root A's ids drop only root A's rows (B keeps i=20,21) OK")


def main() -> None:
    check_two_root_shared_frame_index()
    check_single_recording_unchanged()
    check_missing_source_refuses_frame_only_match()
    check_cam_hold_plan_labels_keyed_by_source()
    check_annotate_hold_two_root_matches_per_root()
    check_hold_refuses_frame_only_collision_across_sessions()
    check_b1_train_rows_two_root()
    check_mask_files_stay_per_root()
    print("attach_ctl key: two-root, single-recording, missing-source, cam_hold, b1, mask-files OK")


if __name__ == "__main__":
    main()
