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

from python.control.echo_link import GAP_RUN_MAX, STATUS_FRESH, STATUS_STALE, EchoGate, EchoRead, EchoRateMeter  # noqa: E402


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
    assert s["tick_med_ms"] == 200.0 or s["tick_med_ms"] == 201.0, s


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


def check_stall_in_long_drive_shows_in_tick_max() -> None:
    # Skeptic probe: 1 h at 15 Hz with one 2 s supervisor stall at 5 min. Whole-session stats.
    ticks, t = [], 0.0
    while t < 3600.0:
        t += 2.0 if abs(t - 300.0) < 1 / 30.0 else 1 / 15.0
        ticks.append(t)
    echoes = [0.1 * k for k in range(1, 36100)]
    g, m, i = EchoGate(), EchoRateMeter(), 0
    for t in ticks:
        while i < len(echoes) and echoes[i] <= t + 1e-9:
            i += 1
        m.observe(g.observe(engaged=True, ego_fb=fb(i), now=t), t)
    s = m.summary()
    assert s["scope"] == "session" and s["ticks"] == len(ticks) - 1, s
    assert 1999.0 <= s["tick_max_ms"] <= 2001.0, s
    assert s["tick_med_ms"] == 67.0 and s["tick_p95_ms"] == 67.0, s  # 1 ms bins: upper edge
    assert s["skipped_total"] == 19 and s["gap_reads"] == 1, s
    assert s["echo_hz"] == 10.0, s


def check_p95_and_max_are_distinct() -> None:
    m = EchoRateMeter()
    t = 0.0
    m.observe(EchoRead(status=STATUS_FRESH, seq=1), t)
    for k, dt in enumerate([0.0625] * 9 + [0.25], start=2):  # binary-exact intervals
        t += dt
        m.observe(EchoRead(status=STATUS_FRESH, seq=k), t)
    s = m.summary()
    assert s["ticks"] == 10, s
    assert s["tick_med_ms"] == 63.0, s
    assert s["tick_p95_ms"] == 250.0 and s["tick_max_ms"] == 250.0, s  # ceil(9.5) = 10th of 10
    t += 0.875
    m.observe(EchoRead(status=STATUS_FRESH, seq=12, skipped=0), t)
    s = m.summary()
    assert s["tick_max_ms"] == 875.0 and s["tick_p95_ms"] == 875.0, s
    for k in range(13, 60):
        t += 0.0625
        m.observe(EchoRead(status=STATUS_FRESH, seq=k), t)
    s = m.summary()
    assert s["tick_max_ms"] == 875.0 and s["tick_p95_ms"] == 63.0, s


def check_quantiles_track_exact_within_bin() -> None:
    rng = random.Random(7)
    m, t, iv = EchoRateMeter(), 0.0, []
    m.observe(EchoRead(status=STATUS_FRESH, seq=1), t)
    for k in range(2, 5000):
        dt = rng.choice([rng.uniform(0.04, 0.09), rng.uniform(0.09, 0.4)] if k % 17 == 0 else [rng.uniform(0.04, 0.09)])
        t += dt
        iv.append(dt * 1000.0)
        m.observe(EchoRead(status=STATUS_FRESH, seq=k), t)
    iv.sort()
    s = m.summary()
    for key, f in (("tick_med_ms", 0.5), ("tick_p95_ms", 0.95)):
        exact = iv[int(-(-f * len(iv) // 1)) - 1]
        assert exact <= s[key] <= exact + 1.0 + 0.05, (key, exact, s[key])
    assert abs(s["tick_max_ms"] - round(iv[-1], 1)) < 0.06, s


def check_mod_reload_keeps_rate_and_counts() -> None:
    # 20 s at 10 Hz, the mod reloads (echo_seq restarts at 1), 20 s more at 10 Hz.
    g, m = EchoGate(), EchoRateMeter()
    reads = []
    for k in range(1, 401):
        t = 0.1 * k
        seq = k if k <= 200 else k - 200
        r = g.observe(engaged=True, ego_fb=fb(seq), now=t)
        m.observe(r, t)
        reads.append(r)
    assert reads[200].status == STATUS_FRESH and reads[200].skipped == -1, reads[200]
    s = m.summary()
    assert s["seq_resets"] == 1, s
    assert s["gap_reads"] == 1 and s["longest_gap_run"] == 1, s   # the step back is a gap read
    assert s["skipped_total"] == 0, s                             # never negative
    assert s["fresh"] == 400, s
    assert s["echo_hz"] == 10.0, s


def check_echo_hz_exact() -> None:
    # Skeptic faefbdf Nit: the first echo of an engagement anchors the count (0 echoes, no
    # interval behind it); every later echo counts its seq advance, a reload counts 1.
    m = EchoRateMeter()
    for e in range(2):
        for k in range(1, 21):
            t = 10.0 * e + 0.125 * k  # binary-exact ticks, one echo each
            m.step(EchoRead(status=STATUS_FRESH, seq=100 * e + k), t, True)
        m.step(EchoRead(), 10.0 * e + 2.75, False)
    s = m.summary()
    assert s["engagements"] == 2 and s["ticks"] == 38, s
    assert s["echo_hz"] == 8.0, s  # 38 echoes over 38 x 0.125 s; counting each first echo gives 8.42
    m = EchoRateMeter()
    for k in range(1, 41):
        seq = k if k <= 20 else k - 20  # the mod reloads at k=21: echo_seq restarts at 1
        m.observe(EchoRead(status=STATUS_FRESH, seq=seq), 0.125 * k)
    s = m.summary()
    assert s["seq_resets"] == 1 and s["ticks"] == 39, s
    assert s["echo_hz"] == 8.0, s  # 19 + 1 (reload) + 19 = 39 echoes over 39 x 0.125 s


def check_step_reports_on_every_deactivation() -> None:
    g, m = EchoGate(), EchoRateMeter()
    assert m.finish() is None  # never engaged: nothing to write
    out = []
    for k in range(1, 31):
        t = 0.1 * k
        active = not (10 < k <= 20)
        r = g.observe(engaged=active, ego_fb=fb(k), now=t)
        out.append(m.step(r, t, active))
    done = [(k + 1, s) for k, s in enumerate(out) if s is not None]
    assert [k for k, _s in done] == [11], done             # once, on the tick it went inactive
    assert done[0][1]["engagements"] == 1 and done[0][1]["ticks"] == 9, done
    end = m.finish()
    assert end is not None and end["engagements"] == 2, end
    assert end["ticks"] == 9 + 9 and end["tick_max_ms"] < 150.0, end  # idle 1 s never counted
    assert m.step(EchoRead(), 9.9, False) is None


def check_trip_from_other_gate_counted_once() -> None:
    # The session echo reads first and trips the gap run; this gate is already off that tick.
    m = EchoRateMeter()
    t = 0.0
    for k in range(1, 11):
        t = 0.1 * k
        m.step(EchoRead(status=STATUS_FRESH, seq=k), t, True)
    m.step(EchoRead(status=STATUS_FRESH, seq=12, skipped=1), 1.1, True)
    m.step(EchoRead(status=STATUS_FRESH, seq=14, skipped=1), 1.2, True)
    trip = EchoRead(status=STATUS_STALE, seq=16, skipped=1)
    s = m.step(EchoRead(), 1.3, False, trip=trip)
    assert s is not None and s["stale_gap_run"] == 1 and s["stale_timer"] == 0, s
    assert s["longest_gap_run"] == GAP_RUN_MAX and s["ticks"] == 12, s
    assert m.step(EchoRead(), 1.4, False, trip=trip) is None
    assert m.summary()["stale_gap_run"] == 1
    # This gate saw the stale read itself: the other gate's same trip is not counted again.
    m2 = EchoRateMeter()
    m2.step(EchoRead(status=STATUS_FRESH, seq=1), 0.1, True)
    m2.step(EchoRead(status=STATUS_STALE, seq=1, since_ms=300.0), 0.4, True)
    s2 = m2.step(EchoRead(), 0.5, False, trip=EchoRead(status=STATUS_STALE, seq=1, since_ms=400.0))
    assert s2["stale_timer"] == 1 and s2["stale_gap_run"] == 0 and s2["ticks"] == 1, s2
    # A trip that is not stale (e.g. override disengage) adds nothing.
    m3 = EchoRateMeter()
    m3.step(EchoRead(status=STATUS_FRESH, seq=1), 0.1, True)
    s3 = m3.step(EchoRead(), 0.2, False, trip=EchoRead(status=STATUS_FRESH, seq=2))
    assert s3["ticks"] == 0 and s3["fresh"] == 1, s3


def check_edges_bins_reengage_and_runs() -> None:
    # interval past the last bin lands in the last bin (quantile clamps to the true max), never wraps
    m = EchoRateMeter()
    assert m.summary()["echo_hz"] is None and m.summary()["tick_max_ms"] is None
    m.observe(EchoRead(status=STATUS_FRESH, seq=1), 0.0)
    assert m.summary()["echo_hz"] is None, m.summary()  # no interval yet: no rate
    for t, k in ((2.5, 2), (5.0, 3), (5.0625, 4)):
        m.observe(EchoRead(status=STATUS_FRESH, seq=k), t)
    s = m.summary()
    assert s["tick_med_ms"] == 2000.0 and s["tick_max_ms"] == 2500.0, s
    # re-engage after a pause: the seq jump across the idle time is not an advance
    g, m = EchoGate(), EchoRateMeter()
    for k in range(1, 21):
        t = 0.1 * k
        m.step(g.observe(engaged=True, ego_fb=fb(k), now=t), t, True)
    for k in range(21, 121):
        t = 0.1 * k
        m.step(g.observe(engaged=False, ego_fb=fb(k), now=t), t, False)
    for k in range(121, 141):
        t = 0.1 * k
        m.step(g.observe(engaged=True, ego_fb=fb(k), now=t), t, True)
    s = m.summary()
    assert s["engagements"] == 2 and s["seq_resets"] == 0, s
    assert abs(s["echo_hz"] - 10.0) < 0.6, s
    # a clean read, or a stale read of either kind, ends a gap run
    for between in (EchoRead(status=STATUS_FRESH, seq=11),
                    EchoRead(status=STATUS_STALE, seq=10, since_ms=310.0)):
        m = EchoRateMeter()
        m.observe(EchoRead(status=STATUS_FRESH, seq=10, skipped=1), 0.1)
        m.observe(between, 0.2)
        m.observe(EchoRead(status=STATUS_FRESH, seq=13, skipped=1), 0.3)
        assert m.summary()["longest_gap_run"] == 1, (between, m.summary())


CHECKS = [
    check_fast_supervisor_no_gap,
    check_gap_run_trip_is_counted,
    check_timer_trip_is_counted,
    check_meter_never_changes_gate,
    check_pause_drops_idle_interval,
    check_stall_in_long_drive_shows_in_tick_max,
    check_p95_and_max_are_distinct,
    check_quantiles_track_exact_within_bin,
    check_mod_reload_keeps_rate_and_counts,
    check_echo_hz_exact,
    check_step_reports_on_every_deactivation,
    check_trip_from_other_gate_counted_once,
    check_edges_bins_reengage_and_runs,
]

if __name__ == "__main__":
    for c in CHECKS:
        c()
        print(f"ok {c.__name__}", flush=True)
    print(f"{len(CHECKS)}/{len(CHECKS)} checks passed")
