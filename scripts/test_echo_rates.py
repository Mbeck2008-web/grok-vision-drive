#!/usr/bin/env python3
"""#130: EchoRateMeter measures supervisor tick vs mod echo rate. Offline, no BeamNG.

The meter is telemetry only. These checks replay exact schedules through the real EchoGate and
assert the meter reports what happened (tick ms, echo Hz, longest gap run, which rule tripped)
and that feeding it never changes a gate read. GAP_RUN_MAX and the rule are untouched (#130:
a rule change is the owner's call).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.control.echo_link import GAP_RUN_MAX, STATUS_STALE, EchoGate, EchoRateMeter  # noqa: E402


def fb(seq):
    return SimpleNamespace(fresh=True, echo_seq=seq, mod_version="99.0.0")


def replay(tick_times, echo_times):
    g, m, reads, i = EchoGate(), EchoRateMeter(), [], 0
    for t in tick_times:
        while i < len(echo_times) and echo_times[i] <= t + 1e-9:
            i += 1
        r = g.observe(engaged=True, ego_fb=fb(i), now=t)
        m.observe(r, t)
        reads.append(r)
        if r.status == STATUS_STALE:
            break
    return reads, m.summary()


def check_fast_supervisor_no_gap() -> None:
    ticks = [k / 15.0 for k in range(1, 151)]
    echoes = [k / 10.0 for k in range(1, 101)]
    reads, s = replay(ticks, echoes)
    assert all(r.status != STATUS_STALE for r in reads), s
    assert s["longest_gap_run"] == 0 and s["gap_reads"] == 0, s
    assert s["tick_med_ms"] == 66.7 and s["tick_max_ms"] == 66.7, s
    assert abs(s["echo_hz"] - 10.0) < 0.3, s
    assert s["stale_gap_run"] == 0 and s["stale_timer"] == 0, s


def check_gap_run_trip_is_counted() -> None:
    # every read skips one echo: 200 ms ticks vs 100 ms echoes
    ticks = [0.2 * k for k in range(1, 20)]
    echoes = [0.1 * k for k in range(1, 400)]
    reads, s = replay(ticks, echoes)
    assert reads[-1].status == STATUS_STALE and reads[-1].since_ms == 0.0, reads[-1]
    assert s["longest_gap_run"] == GAP_RUN_MAX, s
    assert s["stale_gap_run"] == 1 and s["stale_timer"] == 0, s
    assert s["tick_med_ms"] == 200.0, s


def check_timer_trip_is_counted() -> None:
    ticks = [0.05 * k for k in range(1, 40)]
    echoes = [0.1, 0.2]  # echo freezes after 200 ms
    reads, s = replay(ticks, echoes)
    assert reads[-1].status == STATUS_STALE and reads[-1].since_ms > 0.0, reads[-1]
    assert s["stale_timer"] == 1 and s["stale_gap_run"] == 0, s
    assert s["longest_gap_run"] == 0, s


def check_meter_never_changes_gate() -> None:
    rng = random.Random(130)
    t, ticks = 0.0, []
    for _ in range(3000):
        t += (1 / 15.0) * rng.uniform(0.5, 1.5) + (rng.uniform(0.1, 0.3) if rng.random() < 0.05 else 0.0)
        ticks.append(t)
    echoes = [0.1 * k for k in range(1, int(t * 10) + 2)]
    a, b, m, i = EchoGate(), EchoGate(), EchoRateMeter(), 0
    for t in ticks:
        while i < len(echoes) and echoes[i] <= t:
            i += 1
        ra = a.observe(engaged=True, ego_fb=fb(i), now=t)
        rb = b.observe(engaged=True, ego_fb=fb(i), now=t)
        m.observe(rb, t)
        assert ra == rb, (t, ra, rb)
        if ra.status == STATUS_STALE:
            a.reset(); b.reset()
    s = m.summary()
    assert s["fresh"] > 0 and s["tick_max_ms"] is not None, s


def check_pause_drops_idle_interval() -> None:
    m, g = EchoRateMeter(), EchoGate()
    for k, t in enumerate((0.1, 0.2, 0.3), start=1):
        m.observe(g.observe(engaged=True, ego_fb=fb(k), now=t), t)
    m.pause()
    g.reset()
    m.observe(g.observe(engaged=True, ego_fb=fb(4), now=60.0), 60.0)
    m.observe(g.observe(engaged=True, ego_fb=fb(5), now=60.1), 60.1)
    s = m.summary()
    assert s["tick_max_ms"] is not None and s["tick_max_ms"] < 150.0, s


CHECKS = [
    check_fast_supervisor_no_gap,
    check_gap_run_trip_is_counted,
    check_timer_trip_is_counted,
    check_meter_never_changes_gate,
    check_pause_drops_idle_interval,
]

if __name__ == "__main__":
    for c in CHECKS:
        c()
        print(f"ok {c.__name__}", flush=True)
    print(f"{len(CHECKS)}/{len(CHECKS)} checks passed")
