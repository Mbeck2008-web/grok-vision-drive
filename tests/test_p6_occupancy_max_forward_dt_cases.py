"""R4.3: a forward step beyond the large-gap limit gives no confident speed."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_p6_occupancy_reset_threshold_cases import Controlled


def _start(wall_clock):
    c = Controlled(wall_clock)
    c.step(-0.25, 0.0)
    r = c.step(0.0, 0.25)
    assert r["ego"].ok and r["msg"]["ego"]["ok"], r["msg"]["ego"]
    return c


def _invalid(r, label):
    e, o = r["msg"]["ego"], r["ego"]
    assert math.isfinite(o.speed_mps) and math.isfinite(e["speed_mps"]), (label, o, e)
    assert o.ok is False and e["ok"] is False, (label, "untrusted forward gap reported ok=True", o, e)
    assert r["anchors"] == [r["t"]] * 5, (label, r["anchors"], r["t"])


def _case(wall_clock, jump_t, valid=False):
    c = _start(wall_clock)
    r = c.step(jump_t, jump_t + 0.25)
    label = (wall_clock, jump_t)
    if valid:
        assert r["ego"].ok and r["msg"]["ego"]["ok"], (label, r["ego"], r["msg"]["ego"])
        assert abs(r["ego"].speed_mps - 10.0) < 0.05, (label, r["ego"])
        assert abs(r["msg"]["ego"]["speed_mps"] - 12.0) < 0.05, (label, r["msg"]["ego"])
    else:
        _invalid(r, label)
        assert r["memory"][0].size == 0, (label, "stale memory kept across invalid motion")
    prev = r
    for k in (1, 2):
        t = jump_t + 0.25 * k
        n = c.step(t, t + 0.25)
        assert n["ego"].ok and n["msg"]["ego"]["ok"], (label, k, n["ego"], n["msg"]["ego"])
        assert abs(n["ego"].speed_mps - 10.0) < 0.05, (label, k, n["ego"])
        assert abs(n["msg"]["ego"]["speed_mps"] - 12.0) < 0.05, (label, k, n["msg"]["ego"])
        assert [x["prev"] for x in n["calls"]] == [prev["frame"], prev["frame"]], (label, k, n["calls"])
        assert n["anchors"] == [n["t"]] * 5
        prev = n


def test_forward_step_beyond_max_dt_is_not_confident():
    for wall_clock in (False, True):
        # Breaker's jump: moving frames jump to sim_t 1e12.
        c = Controlled(wall_clock)
        for i in range(3):
            last = c.step(10.0 + 0.1 * i, 0.1 * i)
        assert last["ego"].ok and last["msg"]["ego"]["ok"]
        jump = c.step(1e12, 0.3)
        _invalid(jump, (wall_clock, "1e12"))
        prev = jump
        for k in (1, 2):
            n = c.step(1e12 + 0.25 * k, 0.3 + 0.25 * k)
            assert n["ego"].ok and n["msg"]["ego"]["ok"], (wall_clock, k, n["ego"], n["msg"]["ego"])
            assert abs(n["ego"].speed_mps - 10.0) < 0.05, n["ego"]
            assert abs(n["msg"]["ego"]["speed_mps"] - 12.0) < 0.05, n["msg"]["ego"]
            assert [x["prev"] for x in n["calls"]] == [prev["frame"], prev["frame"]], n["calls"]
            prev = n

        # Exactly the 0.45 s forward limit is allowed.
        # Adjacent representable time steps on each clock.
        probe = Controlled(wall_clock)
        anchor = probe.stamp(0.0)
        upper = anchor + 0.45
        while upper - anchor > 0.45:
            upper = math.nextafter(upper, -math.inf)
        while math.nextafter(upper, math.inf) - anchor <= 0.45:
            upper = math.nextafter(upper, math.inf)
        below = math.nextafter(upper, -math.inf) - anchor
        above = math.nextafter(upper, math.inf) - anchor
        assert probe.stamp(below) - anchor < 0.45 < probe.stamp(above) - anchor
        _case(wall_clock, below, valid=True)
        _case(wall_clock, upper - anchor, valid=True)
        _case(wall_clock, above, valid=False)

def test_about_one_million_second_jump_from_nonzero_anchor():
    for wall_clock in (False, True):
        c = Controlled(wall_clock)
        for i, t in enumerate((10.0, 10.1, 10.2)):
            last = c.step(t, 0.1 * i)
        assert last["ego"].ok and last["msg"]["ego"]["ok"]
        target = 10.2 + 1e6 + 1.0
        jump = c.step(target, 0.3)
        _invalid(jump, (wall_clock, "~1e6 s"))
        prev = jump
        for k in (1, 2):
            n = c.step(target + 0.25 * k, 0.3 + 0.25 * k)
            assert n["ego"].ok and n["msg"]["ego"]["ok"], (wall_clock, k, n["ego"], n["msg"]["ego"])
            assert abs(n["ego"].speed_mps - 10.0) < 0.05, n["ego"]
            assert abs(n["msg"]["ego"]["speed_mps"] - 12.0) < 0.05, n["msg"]["ego"]
            assert [x["prev"] for x in n["calls"]] == [prev["frame"], prev["frame"]], n["calls"]
            prev = n
