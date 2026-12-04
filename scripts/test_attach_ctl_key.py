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


def main() -> None:
    check_two_root_shared_frame_index()
    check_single_recording_unchanged()
    check_missing_source_refuses_frame_only_match()
    print("attach_ctl key: two-root, single-recording, missing-source OK")


if __name__ == "__main__":
    main()
