"""R4.2: speed confidence when timestamp jitter exceeds the true frame interval."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_p6_occupancy_reset_threshold_cases import Controlled


def _dense(j):
    c = Controlled()
    # Breaker's moving_back sequence: normal frames alternate with dense frames.
    samples = [(0.1 * i, 0.1 * i) for i in range(3)]
    base = samples[-1][1]
    x = base
    for i in range(100):
        x += 0.1 if i % 3 == 0 else 0.5 * j
        samples.append((round(x + j if i % 2 == 0 else x - j, 9), x))
    rows = []
    for t, physical in samples:
        rows.append(c.step(10.0 + t, physical))
        c.frames = c.frames[-6:]
    violations = []
    valid = 0
    for i, r in enumerate(rows[3:], 3):
        for who, speed, ok, truth in (
            ("ego", r["ego"].speed_mps, r["ego"].ok, 10.0),
            ("occupancy", r["msg"]["ego"]["speed_mps"], r["msg"]["ego"]["ok"], 12.0),
        ):
            assert math.isfinite(speed), (i, who, speed)
            if ok:
                valid += 1
                if abs(speed - truth) > 0.25 * truth:
                    violations.append((i, who, speed))
    assert not violations, ("ok=True outside 25% speed bound", len(violations), violations[:8])
    assert valid > 0, "confidence never recovered"
    assert c.clears == 0, ("memory clears", c.clears)

    return c, rows


def _flags(r, want, label):
    assert r["ego"].ok is want and r["msg"]["ego"]["ok"] is want, (label, r["t"], r["ego"], r["msg"]["ego"])


def test_dense_jitter_0_5ms_frame_7_is_not_confident():
    # ce2c74f7: frame 7, 10.400 -> 10.40125, reported a false zero occupancy speed with ok=True.
    c = Controlled()
    rows = _short_run(c, 0.0005, 8)
    assert abs(rows[6]["t"] - 10.4) < 1e-9 and abs(rows[7]["t"] - 10.40125) < 1e-9
    _flags(rows[6], True, "frame 6")
    _flags(rows[7], False, "frame 7")


def test_dense_jitter_5ms_frame_5_is_not_confident():
    # ce2c74f7: frame 5, 10.2975 -> 10.31, reported a false zero occupancy speed with ok=True.
    c = Controlled()
    rows = _short_run(c, 0.005, 6)
    assert abs(rows[4]["t"] - 10.2975) < 1e-9 and abs(rows[5]["t"] - 10.31) < 1e-9
    _flags(rows[3], True, "frame 3")
    _flags(rows[5], False, "frame 5")


def test_dense_backward_jitter_only_reports_reliable_speed():
    for j in (0.0005, 0.005):
        _dense(j)


def test_jitter_confidence_threshold_just_below_and_above():
    from python.perception.occ_ego import OCC_JITTER_MIN_CONFIDENCE_DT_S as limit

    assert limit == 0.020
    for wall_clock in (False, True):
        for delta, want in ((-0.0001, False), (0.0, True), (0.0001, True)):
            c = Controlled(wall_clock)
            c.step(-0.125, 0.0)
            _flags(c.step(0.125, 0.25), True, "normal")
            c.step(0.0, 0.25)
            dt = limit + delta
            r = c.step(dt, 0.25 + dt)
            if wall_clock and delta == 0.0:
                # Epoch-based wall time cannot represent every decimal boundary exactly.
                want = r["mem"]["dt"] >= limit
            _flags(r, want, (wall_clock, delta, r["mem"]["dt"]))
            assert r["anchors"] == [r["t"]] * 5
            assert c.clears == 0

        c = Controlled(wall_clock)
        c.step(10.0, 0.0)
        c.step(10.125, 0.125)
        c.step(10.124, 0.125)
        state = [10.124, 0.125]

        def advance(dt):
            state[0] += dt
            state[1] += dt
            return c.step(state[0], state[1])

        _flags(advance(0.1), True, "first reliable interval")
        short = advance(0.005)
        _flags(short, False, "short interval after one reliable interval")
        assert short["memory"][0].size > 0
        _flags(advance(0.1), True, "recovery 1")
        _flags(advance(0.1), True, "recovery 2")
        # Two consecutive reliable intervals end jitter mode; the normal 1 ms floor applies again.
        _flags(advance(0.005), True, "monotonic clock recovered")

        # Recovery requires two consecutive reliable intervals: an untrusted
        # short interval or another backward step restarts the count.
        for interruption in ("short", "backward"):
            c = Controlled(wall_clock)
            state = [10.125, 0.0]
            c.step(10.0, 0.0)
            _flags(c.step(state[0], state[0] - 10.125), True, "normal")

            def move(dt):
                state[0] += dt
                state[1] += abs(dt)
                return c.step(state[0], state[1])

            _flags(move(-0.0005), False, "enter jitter")
            _flags(move(0.1), True, "reliable interval before interruption")
            _flags(move(0.005 if interruption == "short" else -0.0005), False, interruption)
            _flags(move(0.1), True, (interruption, "recovery restarted"))
            _flags(move(0.005), False, (interruption, "only one reliable interval"))
            _flags(move(0.1), True, (interruption, "recovery 1"))
            _flags(move(0.1), True, (interruption, "recovery 2"))
            _flags(move(0.005), True, (interruption, "recovered"))
            assert c.clears == 0

        # A backward step beyond the 20 ms tolerance re-anchors and must also
        # restart the recovery count (kills J10).
        c = Controlled(wall_clock)
        state = [10.125, 0.0]
        c.step(10.0, 0.0)
        _flags(c.step(state[0], state[0] - 10.125), True, "normal")

        def move_far(dt):
            state[0] += dt
            state[1] += abs(dt)
            return c.step(state[0], state[1])

        _flags(move_far(-0.0005), False, "enter jitter")
        _flags(move_far(0.1), True, "reliable interval before re-anchoring backstep")
        back = move_far(-0.05)
        _flags(back, False, "re-anchoring backstep")
        assert back["anchors"] == [back["t"]] * 5, back["anchors"]
        _flags(move_far(0.1), True, "one reliable interval after re-anchor")
        _flags(move_far(0.005), False, "recovery count was restarted by the backstep")
        _flags(move_far(0.1), True, "recovery 1")
        _flags(move_far(0.1), True, "recovery 2")
        _flags(move_far(0.005), True, "recovered")
        assert c.clears == 0

def _short_run(c, j, count):
    x = 0.2
    samples = [(10.0 + 0.1 * i, 0.1 * i) for i in range(3)]
    for i in range(count - 3):
        x += 0.1 if i % 3 == 0 else 0.5 * j
        samples.append((10.0 + round(x + j if i % 2 == 0 else x - j, 9), x))
    return [c.step(t, physical) for t, physical in samples]
