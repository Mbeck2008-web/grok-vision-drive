"""R4.3: forward 20 ms confidence at nonzero anchors and jitter-state transitions."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_p6_occupancy_reset_threshold_cases import Controlled


class Absolute(Controlled):
    """Feed absolute time stamps on either clock."""

    def stamp(self, t):
        return t

    def feed(self, t, physical, clock="sim"):
        self.wall_clock = clock == "wall"
        return self.step(t, physical)


def _state(r):
    return bool(r["ego"].ok), bool(r["msg"]["ego"]["ok"])


def _warm(clock, anchor):
    c = Absolute()
    c.feed(anchor - 0.2, 0.0, clock)
    c.feed(anchor - 0.1, 0.1, clock)
    r = c.feed(anchor, 0.2, clock)
    assert _state(r) == (True, True), r["msg"]["ego"]
    assert r["anchors"] == [anchor] * 5, r["anchors"]
    return c


def _jitter(clock, anchor):
    c = _warm(clock, anchor)
    r = c.feed(anchor - 0.005, 0.2, clock)
    assert _state(r) == (False, False), (clock, anchor, _state(r))
    assert c.ego._clock_jitter and c.rt.ego._clock_jitter
    assert r["anchors"] == [anchor] * 5
    return c


def test_forward_confidence_boundary_from_nonzero_anchors():
    clocks = (("sim", 10.2), ("wall", 10.2), ("wall", 1.8e9), ("wall", 1.8e9 + 10.2),
              ("sim", 1.8e9 + 10.2))
    failures = []
    for clock, anchor in clocks:
        for delta, expected in ((0.0199, False), (0.0200, True), (0.0201, True)):
            c = _jitter(clock, anchor)
            r = c.feed(anchor + delta, 0.2 + delta, clock)
            if _state(r) != (expected, expected):
                failures.append((clock, anchor, delta, (anchor + delta) - anchor, _state(r)))
            assert r["anchors"] == [anchor + delta] * 5
    assert not failures, ("forward confidence boundary", failures)


def test_forward_confidence_uses_same_one_microsecond_slack():
    # Exact timestamp differences immediately below, at and above the 1 microsecond slack edge.
    edge = 0.0200 - 1e-6
    for t, expected in ((0.019998, False), (math.nextafter(edge, 0.0), False),
                        (edge, True), (math.nextafter(edge, 1.0), True)):
        c = _jitter("sim", 0.0)
        r = c.feed(t, 0.2 + t, "sim")
        assert _state(r) == (expected, expected), (t, _state(r), expected)


def test_duplicate_stamp_does_not_arm_jitter_guard():
    for clock, anchor in (("sim", 10.2), ("wall", 1.8e9 + 10.2)):
        c = _warm(clock, anchor)
        dup = c.feed(anchor, 0.2, clock)
        assert _state(dup) == (False, False), (clock, _state(dup))
        assert dup["anchors"] == [anchor] * 5
        r = c.feed(anchor + 0.005, 0.205, clock)
        assert _state(r) == (True, True), (clock, "5 ms after duplicate", _state(r))
        assert not c.ego._clock_jitter and not c.rt.ego._clock_jitter


def test_clock_switch_clears_jitter_guard():
    c = _jitter("sim", 10.2)
    sw = c.feed(1000.4, 0.3, "wall")
    assert _state(sw) == (True, True), ("switch", _state(sw))
    r = c.feed(1000.405, 0.305, "wall")
    assert _state(r) == (True, True), ("5 ms wall step after switch", _state(r))
    assert not c.ego._clock_jitter and not c.rt.ego._clock_jitter

def test_lost_motion_after_uncertain_jitter_frame_clears_memory():
    for clock, anchor in (("sim", 10.2), ("wall", 1.8e9 + 10.2)):
        c = _jitter(clock, anchor)
        short = c.feed(anchor + 0.005, 0.205, clock)
        assert _state(short) == (False, False), (clock, _state(short))
        assert short["memory"][0].size > 0
        assert c.ego._jitter_motion and c.rt.ego._jitter_motion
        # An impossible displacement loses visual odometry on the next interval.
        lost = c.feed(anchor + 0.105, 1000.0, clock)
        assert _state(lost) == (False, False), (clock, _state(lost))
        assert not c.ego._jitter_motion and not c.rt.ego._jitter_motion
        assert lost["memory"][0].size == 0, (clock, "stale uncertain flag kept lost-VO memory")
