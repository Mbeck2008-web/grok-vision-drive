"""R4.3.1: ego and occupancy speed confidence ends above the data-derived forward limit."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_p6_occupancy_forward_confidence_cases import Absolute


def _run(clock, anchor, gap, expected):
    c = Absolute()
    c.feed(anchor - 0.2, -0.2, clock)
    c.feed(anchor - 0.1, -0.1, clock)
    warm = c.feed(anchor, 0.0, clock)
    label = (clock, anchor, gap)
    assert warm["ego"].ok and warm["msg"]["ego"]["ok"], (label, warm["msg"]["ego"])
    assert warm["memory"][0].size > 0

    target = anchor + gap
    r = c.feed(target, 0.1, clock)
    state = (bool(r["ego"].ok), bool(r["msg"]["ego"]["ok"]))
    assert state == (expected, expected), (label, "forward gap confidence", state, r["ego"], r["msg"]["ego"])
    assert r["anchors"] == [target] * 5, (label, r["anchors"], target)
    if expected:
        assert r["memory"][0].size > 0, (label, "valid interval cleared memory")
    else:
        # Lost visual odometry does not carry old occupancy memory across the gap.
        assert r["memory"][0].size == 0, (label, "stale memory kept")

    # Tracker's independent K27 large-gap reset: ordinary multi-second gaps retain history.
    if gap < 1000.0:
        assert r["tracks"] and all(len(hist) == 4 for _, hist in r["tracks"]), (label, r["tracks"])

    prev = r
    physical = 0.1
    for k in (1, 2):
        t = target + 0.1 * k
        physical = 0.1 + (t - target)
        n = c.feed(t, physical, clock)
        assert n["ego"].ok and n["msg"]["ego"]["ok"], (label, k, n["ego"], n["msg"]["ego"])
        assert abs(n["ego"].speed_mps - 10.0) < 0.05, (label, k, n["ego"])
        assert abs(n["msg"]["ego"]["speed_mps"] - 12.0) < 0.05, (label, k, n["msg"]["ego"])
        assert [x["prev"] for x in n["calls"]] == [prev["frame"], prev["frame"]], (label, k, n["calls"])
        assert n["memory"][0].size > 0
        prev = n


def test_forward_dt_boundary_from_recorded_clip_intervals():
    # Exact stored differences: sim clock starting at zero.
    for gap, expected in ((math.nextafter(0.45, 0.0), True), (0.45, True),
                          (math.nextafter(0.45, math.inf), False)):
        _run("sim", 0.0, gap, expected)
    for clock, anchor in (("sim", 10.2), ("wall", 1.8e9 + 10.2)):
        for gap, expected in ((0.449, True), (0.451, False)):
            _run(clock, anchor, gap, expected)
        # Nearest stored interval at the nominal boundary.
        probe = anchor + 0.45
        if probe - anchor > 0.45:
            probe = math.nextafter(probe, -math.inf)
        while math.nextafter(probe, math.inf) - anchor <= 0.45:
            probe = math.nextafter(probe, math.inf)
        _run(clock, anchor, probe - anchor, True)
        _run(clock, anchor, math.nextafter(probe, math.inf) - anchor, False)


def test_ten_second_forward_jump_is_not_confident():
    for clock, anchor in (("sim", 10.2), ("wall", 1.8e9 + 10.2)):
        _run(clock, anchor, 10.0, False)
