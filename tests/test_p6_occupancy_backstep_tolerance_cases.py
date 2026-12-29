"""R4.2 option B: jitter-scale backsteps are skips measured from the kept anchor."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_p6_occupancy_reset_threshold_cases import Controlled


def _kept(row, anchor_t, label):
    assert row["anchors"] == [anchor_t] * 5, (label, row["anchors"], anchor_t)
    assert row["ego"].ok is False and row["msg"]["ego"]["ok"] is False, (label, row["ego"], row["msg"]["ego"])


def test_backward_ladder_reanchors_on_second_backward_frame():
    from python.perception.occ_ego import OCC_JITTER_MIN_CONFIDENCE_DT_S as tol

    assert tol == 0.020
    for wall_clock in (False, True):
        c = Controlled(wall_clock)
        rows = [c.step(t, 0.1 * i) for i, t in enumerate((10.0, 10.1, 10.2))]
        anchor = rows[-1]["t"]
        # 10.20 -> 10.19 is a 10 ms backstep from the kept anchor: skip.
        first = c.step(10.19, 0.31)
        _kept(first, anchor, (wall_clock, "10.19"))
        # 10.18 is a nominal 20 ms cumulative backstep from the kept anchor 10.20.
        # It is the 2nd backward frame and must re-anchor, despite float error
        # (10.18 - 10.20 is about -0.019999999999999574).
        second = c.step(10.18, 0.32)
        assert second["anchors"] == [second["t"]] * 5, (wall_clock, "10.18", second["anchors"])
        assert second["ego"].ok is False and second["msg"]["ego"]["ok"] is False
        assert c.clears == 0
        # The next frame measures from the new anchor at 10.18.
        nxt = c.step(10.28, 0.42)
        assert nxt["anchors"] == [nxt["t"]] * 5
        dt = nxt["t"] - second["t"]
        assert abs(dt - 0.10) < 1e-6, dt
        assert abs(nxt["mem"]["dt"] - dt) < 1e-9
        assert [x["prev"] for x in nxt["calls"]] == [second["frame"], second["frame"]], nxt["calls"]


def test_skipped_backstep_next_dt_uses_kept_anchor():
    for wall_clock in (False, True):
        c = Controlled(wall_clock)
        rows = [c.step(t, 0.1 * i) for i, t in enumerate((10.0, 10.1, 10.2))]
        anchor = rows[-1]
        skipped = c.step(10.19, 0.21)
        _kept(skipped, anchor["t"], (wall_clock, "skipped"))
        nxt = c.step(10.25, 0.25)
        dt = nxt["t"] - anchor["t"]
        assert abs(dt - 0.05) < 1e-6, dt
        assert abs(nxt["mem"]["dt"] - dt) < 1e-9, (nxt["mem"]["dt"], dt)
        assert abs(nxt["msg"]["ego"]["dt_s"] - 0.05) < 1e-6, nxt["msg"]["ego"]["dt_s"]
        assert [x["prev"] for x in nxt["calls"]] == [anchor["frame"], anchor["frame"]], nxt["calls"]
        assert nxt["ego"].ok and nxt["msg"]["ego"]["ok"]
        assert abs(nxt["ego"].speed_mps - 10.0) < 1e-4, nxt["ego"]
        assert abs(nxt["msg"]["ego"]["speed_mps"] - 12.0) < 0.01, nxt["msg"]["ego"]
        assert c.clears == 0
        assert nxt["memory"][0].size > 0


def test_backstep_tolerance_boundary_skip_below_reanchor_at_and_above():
    # -19.9 ms skips; -20.0 ms and -20.1 ms re-anchor (>= tolerance, like the forward >= rule).
    for wall_clock in (False, True):
        for back, reanchor in ((0.0199, False), (0.0200, True), (0.0201, True)):
            c = Controlled(wall_clock)
            base = 10.2
            for i, t in enumerate((10.0, 10.1, base)):
                last = c.step(t, 0.1 * i)
            anchor = last["t"]
            row = c.step(base - back, 0.3)
            if reanchor:
                assert row["anchors"] == [row["t"]] * 5, (wall_clock, back, row["anchors"])
            else:
                _kept(row, anchor, (wall_clock, back))
            assert row["ego"].ok is False and row["msg"]["ego"]["ok"] is False
            assert c.clears == 0
            nxt = c.step(base - back + 0.1, 0.4)
            expected_prev = row["frame"] if reanchor else last["frame"]
            assert [x["prev"] for x in nxt["calls"]] == [expected_prev, expected_prev], (wall_clock, back, nxt["calls"])
            ref = row["t"] if reanchor else anchor
            assert abs(nxt["mem"]["dt"] - (nxt["t"] - ref)) < 1e-9, (wall_clock, back, nxt["mem"]["dt"])


def test_backstep_at_float_slack_edge_reanchors():
    # Kills B22 (< becomes <=). A backstep of exactly 0.019999 s is inside the
    # 1 us float slack below 20 ms, so it counts as >= the tolerance and re-anchors.
    # 0.019998 s is outside the slack and stays a skip.
    for back, reanchor in ((0.019998, False), (0.019999, True)):
        c = Controlled(False)
        last = None
        # Anchor at 0.0 so the stored difference is exactly the requested backstep.
        for i, t in enumerate((-0.2, -0.1, 0.0)):
            last = c.step(t, 0.1 * i)
        anchor = last["t"]
        assert anchor == 0.0
        row = c.step(-back, 0.3)
        measured = row["t"] - anchor
        if reanchor:
            assert measured == -0.019999, measured
            assert row["anchors"] == [row["t"]] * 5, (back, measured, row["anchors"])
        else:
            _kept(row, anchor, (back, measured))
        assert c.clears == 0
