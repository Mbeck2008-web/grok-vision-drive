#!/usr/bin/env python3
"""Collect watchdog / liveness / excursion / boundary safety fuzz + property tests.

BREAKER method (swarm-4): invariants first, then Hypothesis (when installed), a seeded
deterministic fuzz (always) and extreme-value probes; every fixed bug is pinned.

Targets: python/collect/liveness.py, tech_watchdog.py, excursion.py, boundary.py.
None of them is sha256-pinned (HAND_RULE_PINS).

Fixed bugs pinned here (origin/main 95254d6d -> branch):
  L1  is_tipped: NaN / +inf up_z and NaN dir_z read as upright. Now tipped.
  L2  is_tipped / car_is_driving / Liveness / ImpactWatch / YieldGuard / SettleWindow /
      bad_row_reasons: 10**400 inputs raised OverflowError. Now handled (+-inf).
  L3  car_is_driving: +inf speed counted as driving. Now False.
  L4  Liveness.update: NaN / +inf speed while the AI should move reset the stall timer.
      Now a stall like a missing speed.
  L5  Liveness.update: NaN dt froze the stall timer. Now the stall is over (stationary).
  L6  Liveness.update: a NaN damage reading became the baseline, hiding the next spike.
  L8  ImpactWatch: NaN / +inf speed after an impact reset the post-impact stall.
  L9  YieldGuard.update: NaN / inf speed counted as moving.
  L10 SettleWindow.active: NaN clock ended the settle window. Now it stays flagged.
  L11 bad_row_reasons: NaN dir_z not tipped; NaN dt_s never accumulated a stall.
  L12 wait_for_stable_rate: NaN / inf clock reported stable after 2e6 polls.
  B1  BoundaryDefer.hold: NaN clock released a hold (switched mid-maneuver).
  B2  CarryOver.add: inf waited poisoned owed / total with inf.
  E1  excursion._speed and users: 10**400 speed raised OverflowError. Now "no speed".
  E2  weave_plan: NaN / inf room_m planned a weave. Now refused.
  E3  unsafe_reason: NaN offset (cruise) / NaN heading (move) read as safe; NaN paint read as inside.
  E4  ExcursionClock.update: NaN dt froze an active move forever. Now abort bad_dt.
  E5  targets_for: NaN / inf lane width raised or planned. Now None.
  E6  excursion_gap_bounds: 10**400 raised OverflowError. Now ValueError.
  E7  excursion_commands: NaN / inf speed emitted ai.setSpeed(nan/inf). Now 0.0.
  T1  wait_port_closed: NaN / inf timeout never expired (hung). Now False.
  T2  wait_tech_hello: inf timeout never expired (hung). Now False.
  T3  clip_tech_fail_reason: non-dict collect.json / unhashable stop_reason crashed.

Runs without pytest (plain functions + __main__), ASCII-only output.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import resource  # POSIX only (absent on Windows)
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


def _peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (POSIX, macOS, Windows)."""
    if resource is not None:
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return ru / float(1024 ** 3) if sys.platform == "darwin" else ru / float(1024 * 1024)
    if sys.platform == "win32":  # pragma: no cover - Windows
        import ctypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
    return 0.0


ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from gvd_test_env import skip_check  # noqa: E402
except Exception:  # pragma: no cover - bare checkout without the helper
    def skip_check(name: str, why: str) -> None:
        print("SKIP " + name + ": " + why, flush=True)

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except ImportError:  # seeded deterministic fuzz below still runs every property
    _HAS_HYPOTHESIS = False

from python.collect import boundary as B  # noqa: E402
from python.collect import excursion as E  # noqa: E402
from python.collect import liveness as L  # noqa: E402
from python.collect import tech_watchdog as T  # noqa: E402

RSS_BUDGET_GB = 12.0
TIME_BUDGET_S = 600.0
NAN, INF = float("nan"), float("inf")
BIG = 10 ** 400
SEED = 20261222
PASSED: list[str] = []
NOLOG = lambda s: None  # noqa: E731


def ok(name: str, detail: str = "") -> None:
    PASSED.append(name)
    print("PASS " + name + ((": " + detail) if detail else ""), flush=True)


def _hyp(fn: Any) -> None:
    if not _HAS_HYPOTHESIS:
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            raise AssertionError("FAIL " + fn.__name__ + ": hypothesis missing under CI (requirements.txt pins it)")
        skip_check(fn.__name__, "hypothesis not installed (seeded deterministic fuzz still ran)")
        return
    fn()


class _Timeout(Exception):
    pass


@contextlib.contextmanager
def time_limit(seconds: float) -> Any:
    """Fail instead of hanging (POSIX alarm; a no-op elsewhere)."""
    if not hasattr(signal, "setitimer"):  # pragma: no cover - Windows
        yield
        return

    def _raise(sig: int, frame: Any) -> None:
        raise _Timeout("hung longer than %.1fs" % seconds)

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def quiet(fn: Any, *a: Any, **kw: Any) -> Any:
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def raises(exc: Any, fn: Any, *a: Any, **kw: Any) -> bool:
    try:
        quiet(fn, *a, **kw)
    except exc:
        return True
    except BaseException:
        return False
    return False


# ---------------------------------------------------------------- liveness
def l1_tipped_unknown_orientation() -> None:
    for up in (NAN, INF):
        assert L.is_tipped(0.0, up) is True, up
        assert L.is_tipped(None, up) is True, up
    assert L.is_tipped(NAN) is True
    assert L.is_tipped(NAN, None) is True
    # main contract kept: finite values, -inf, None
    assert L.is_tipped(0.0, 0.9) is False and L.is_tipped(0.0, 0.4) is True
    assert L.is_tipped(0.0, -INF) is True and L.is_tipped(INF) is True and L.is_tipped(-INF) is True
    assert L.is_tipped(None) is False and L.is_tipped(0.2) is False and L.is_tipped(0.31) is True
    assert L.is_tipped(1.0, 0.9) is False  # up vector wins when known
    ok("l1_tipped_unknown_orientation")


def l2_bigint_no_overflow() -> None:
    for b in (BIG, -BIG):
        assert L.is_tipped(0.0, b) is True  # unknown orientation -> tipped
        assert L.is_tipped(b) is True
        assert L.car_is_driving(b, 0.0) is False
        lv = L.Liveness()
        lv.update(0.1, 5.0, 0.0, 0.0, ai_should_move=True)
        lv.update(b, 0.0, 0.0, b, ai_should_move=True)
        w = L.ImpactWatch()
        w.update(b, 10.0)
        w.update(0.1, b)
        g = L.YieldGuard(min_yield=0.5)
        g.update(b, 5.0, False, False)
        g.update(0.1, b, False, False)
        L.YieldGuard(min_yield=b, window_s=b)
        s = L.SettleWindow(span_s=b)
        s.start(b)
        s.active(b)
        rows = [{"i": 0, "dt_s": b, "ego": {"speed_mps": b, "dir": [1, 0, b], "damage": b}}]
        L.bad_row_reasons(rows)
        L.motion_issue_lines(rows)
    ok("l2_bigint_no_overflow")


def l3_car_is_driving_nonfinite() -> None:
    assert L.car_is_driving(INF, 0.0) is False
    assert L.car_is_driving(NAN, 0.0) is False
    assert L.car_is_driving(-INF, 0.0) is False
    assert L.car_is_driving(1.0, NAN) is False
    assert L.car_is_driving(1.0, 0.0) is True
    assert L.car_is_driving(0.99, 0.0) is False
    assert L.car_is_driving(None, 0.0) is False
    ok("l3_car_is_driving_nonfinite")


def _stall_after(speed: Any, dt: Any = 1.0, n: int = 12) -> str:
    lv = L.Liveness()
    out = ""
    for _ in range(n):
        out = lv.update(dt, speed, 0.0, 0.0, ai_should_move=True)
    return out


def l4_liveness_nonfinite_speed_is_stall() -> None:
    for sp in (NAN, INF, BIG):
        assert _stall_after(sp) == "stationary", sp
    assert _stall_after(None) == "stationary"
    assert _stall_after(0.0) == "stationary"
    assert _stall_after(5.0) == ""
    assert _stall_after(-INF) == "stationary"
    # not moving expected: no stall
    lv = L.Liveness()
    for _ in range(20):
        assert lv.update(1.0, NAN, 0.0, 0.0, ai_should_move=False) == ""
    ok("l4_liveness_nonfinite_speed_is_stall")


def l5_liveness_nan_dt() -> None:
    lv = L.Liveness()
    assert lv.update(NAN, 0.0, 0.0, 0.0, ai_should_move=True) == "stationary"
    lv = L.Liveness()
    assert lv.update(NAN, 5.0, 0.0, 0.0, ai_should_move=True) == ""  # moving: dt unused, as main
    assert _stall_after(0.0, dt=-1.0) == ""  # negative dt still ignored
    ok("l5_liveness_nan_dt")


def l6_liveness_nan_damage() -> None:
    lv = L.Liveness()
    assert lv.update(0.1, 5.0, 0.0, 0.0, ai_should_move=True) == ""
    assert lv.update(0.1, 5.0, 0.0, NAN, ai_should_move=True) == ""
    assert lv.prev_damage == 0.0
    assert lv.update(0.1, 5.0, 0.0, 1000.0, ai_should_move=True) == "damage"
    lv = L.Liveness()
    lv.update(0.1, 5.0, 0.0, 0.0, ai_should_move=True)
    assert lv.update(0.1, 5.0, 0.0, INF, ai_should_move=True) == "damage"  # +inf spike kept
    lv = L.Liveness()
    lv.update(0.1, 5.0, 0.0, 0.0, ai_should_move=True)
    assert lv.update(0.1, 5.0, 0.0, 399.9, ai_should_move=True) == ""
    ok("l6_liveness_nan_damage")


def l8_impact_nonfinite_speed() -> None:
    for sp in (NAN, INF, BIG, None):
        w = L.ImpactWatch()
        w.update(0.1, 10.0)
        w.update(0.1, 0.0)
        assert w.open
        for _ in range(25):
            w.update(0.1, sp)
        assert w.should_respawn() is True, sp
    w = L.ImpactWatch()
    w.update(0.1, 10.0)
    w.update(0.1, 0.0)
    for _ in range(25):
        w.update(0.1, 5.0)
    assert w.should_respawn() is False and w.stall_s == 0.0
    # -inf speed is a huge drop: still an impact, as main
    w = L.ImpactWatch()
    w.update(0.1, 10.0)
    assert w.update(0.1, -INF) == INF
    # NaN speed is not scored as an impact
    w = L.ImpactWatch()
    w.update(0.1, 10.0)
    assert w.update(0.1, NAN) is None and not w.open
    ok("l8_impact_nonfinite_speed")


def l9_yield_nonfinite_speed() -> None:
    for sp in (NAN, INF, -INF, BIG):
        g = L.YieldGuard(min_yield=0.5)
        for _ in range(5):
            assert g.update(0.1, sp, False, False) is False
        assert len(g.rows) == 0 and g.moving_s == 0.0, sp
    g = L.YieldGuard(min_yield=0.5)
    g.update(0.1, 5.0, False, False)
    assert len(g.rows) == 1
    ok("l9_yield_nonfinite_speed")


def l10_settle_nan_clock() -> None:
    s = L.SettleWindow()
    assert s.active(NAN) is False  # never started
    s.start(0.0)
    assert s.active(NAN) is True
    assert s.active(1.0) is True and s.active(3.0) is False
    assert s.active(INF) is False and s.active(-INF) is True
    assert s.active(BIG) is False and s.active(-BIG) is True
    ok("l10_settle_nan_clock")


def l11_bad_rows() -> None:
    row = {"i": 0, "dt_s": 0.1, "ego": {"speed_mps": 5.0, "dir": [1, 0, NAN]}}
    assert L.bad_row_reasons([row]) == {0: "tipped"}
    rows = [{"i": i, "dt_s": NAN, "ego": {"speed_mps": 0.0, "dir": [1, 0, 0]}} for i in range(3)]
    assert L.bad_row_reasons(rows) == {0: "stationary", 1: "stationary", 2: "stationary"}
    rows = [{"i": i, "dt_s": None, "ego": {"speed_mps": 0.0, "dir": [1, 0, 0]}} for i in range(30)]
    assert L.bad_row_reasons(rows) == {}  # missing dt still counts 0, as main
    rows = [{"i": i, "dt_s": 1.0, "ego": {"speed_mps": NAN, "dir": [1, 0, 0]}} for i in range(30)]
    assert L.bad_row_reasons(rows) == {i: "stationary" for i in range(30)}  # present but unknown speed: stall
    rows = [{"i": i, "dt_s": 1.0, "ego": {"dir": [1, 0, 0]}} for i in range(30)]
    assert L.bad_row_reasons(rows) == {}  # legacy rows without speed are exempt
    ok("l11_bad_rows")


class _ConstClk:
    def __init__(self, v: float) -> None:
        self.v = v
        self.calls = 0

    def now(self) -> float:
        self.calls += 1
        return self.v

    def sleep(self, s: float) -> None:
        pass


class _StepClk:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(0.0, s) if s == s else 0.0


def l12_wait_for_stable_rate_bad_clock() -> None:
    for v in (NAN, INF, -INF):
        c = _ConstClk(v)
        with time_limit(5.0):
            r = L.wait_for_stable_rate(lambda: True, now=c.now, sleep=c.sleep)
        assert r[0] is False and r[4] == 0, (v, r)
    c = _StepClk()
    r = L.wait_for_stable_rate(lambda: True, now=c.now, sleep=c.sleep)
    assert r[0] is True, r
    c = _StepClk()
    with time_limit(5.0):
        r = L.wait_for_stable_rate(lambda: True, now=c.now, sleep=c.sleep, timeout_s=BIG)
    assert r[0] is True
    ok("l12_wait_for_stable_rate_bad_clock")


# ---------------------------------------------------------------- boundary
def b1_boundary_nan_clock() -> None:
    d = B.BoundaryDefer("segment")
    assert quiet(d.hold, 0.0, "weave") is True
    assert quiet(d.hold, NAN, "weave") is True and d.since == 0.0
    assert quiet(d.hold, 5.0, "weave") is True
    assert quiet(d.hold, 5.0, "") is False and d.waited_s == 5.0
    d = B.BoundaryDefer("segment")
    quiet(d.hold, 0.0, "weave")
    assert quiet(d.hold, 31.0, "weave") is False and d.waited_s == 31.0  # cap
    d = B.BoundaryDefer("segment")
    quiet(d.hold, 0.0, "weave")
    assert quiet(d.hold, BIG, "weave") is False  # huge clock passes the cap
    assert quiet(d.hold, 0.0, "") is False  # not held, cruise: switch now
    d = B.BoundaryDefer("segment", cap_s=BIG)
    quiet(d.hold, 0.0, "weave")
    assert quiet(d.hold, 1e6, "weave") is True
    ok("b1_boundary_nan_clock")


def b2_carry_over() -> None:
    c = B.CarryOver()
    c.add(INF, 10.0, 100.0)
    assert c.owed_s == 0.0 and c.total_s == 0.0 and c._rate == 0.0
    c.add(BIG, 10.0, 100.0)
    assert c.owed_s == 0.0
    c.add(10.0, 10.0, 100.0)
    assert abs(c.owed_s - 10.0) < 1e-12 and abs(c._rate - 10.0 / 90.0) < 1e-12
    assert c.repay(NAN) == 0.0 and c.owed_s == 10.0 and c._at == 10.0
    got = c.repay(19.0)
    assert abs(got - 1.0) < 1e-9, got
    c.add(NAN, 19.0, 100.0)
    assert math.isfinite(c.owed_s)
    c2 = B.CarryOver()
    c2.add(10.0, 10.0, BIG)
    assert c2._rate == 0.0
    ok("b2_carry_over")


# ---------------------------------------------------------------- excursion
def e1_bigint_speed() -> None:
    for b in (BIG, -BIG):
        assert E._speed(b) is None
        assert E.weave_wave_m(b) == E.WEAVE_WAVE_M
        assert E.weave_amp_cap_m(b) == E.WEAVE_AMP_HI_M
        assert E.speed_band(b) == "na"
        assert E.ramp_length_m(3.0, b) is None
        assert E.plan_speed(b, 10.0) == (10.0, None, "target_fallback")
        assert E.overspeed(b, 10.0) is False
        assert E.weave_plan(b, 0.5) == (0.5, 40.0)
        E.weave_plan(10.0, b)
        E.maneuver_length_m("lane_change", 3.0, b)
    ok("e1_bigint_speed")


def e2_weave_plan_room() -> None:
    assert E.weave_plan(10.0, NAN) is None
    assert E.weave_plan(10.0, INF) is None
    assert E.weave_plan(10.0, BIG) is None
    assert E.weave_plan(10.0, 1.0) == (0.6, 50.0)
    assert E.weave_plan(10.0, -INF) is None
    ok("e2_weave_plan_room")


def _unsafe(**kw: Any) -> str:
    base = dict(offset_m=0.0, heading_rad=0.0, lane_width_m=3.5, off_road=False, near_junction=False,
                traffic=False, phase="cruise")
    base.update(kw)
    return E.unsafe_reason(**base)


def e3_unsafe_reason_nan() -> None:
    assert _unsafe(offset_m=NAN) == "road_edge"
    assert _unsafe(offset_m=BIG) == "road_edge"
    assert _unsafe(offset_m=5.0, lane_width_m=BIG) == "road_edge"
    assert _unsafe(heading_rad=NAN, phase="weave") == "heading"
    assert _unsafe(heading_rad=BIG, phase="weave") == "heading"
    assert _unsafe(heading_rad=NAN, phase="cruise") == ""  # heading not checked in cruise, as main
    assert _unsafe(offset_m=None) == "" and _unsafe(offset_m=1.0) == ""
    assert _unsafe(offset_m=5.0) == "road_edge"
    assert _unsafe(heading_rad=0.1, phase="weave") == ""
    assert E.body_past_paint_edge((NAN, 1.5), 0.9) is True
    assert E.body_past_paint_edge((-1.5, NAN), 0.9) is True
    assert E.body_past_paint_edge((BIG, 1.0), 0.9) is True
    assert E.body_past_paint_edge((-1.5, 1.5), 0.9) is False
    assert E.body_past_paint_edge((-0.5, 1.5), 0.9) is True
    ok("e3_unsafe_reason_nan")


def _clock_update(c: Any, dt: Any, **kw: Any) -> Any:
    base = dict(offset_m=0.0, heading_rad=0.0, lane_width_m=3.5)
    base.update(kw)
    return c.update(dt, **base)


def e4_clock_nan_dt() -> None:
    for ph in ("weave", "lane_change", "recover"):
        c = E.ExcursionClock()
        c.phase = ph
        e = _clock_update(c, NAN)
        assert e.phase == "abort" and e.reason == "bad_dt", (ph, e)
    c = E.ExcursionClock()
    assert _clock_update(c, NAN).phase == "cruise" and c.phase_t == 0.0
    c = E.ExcursionClock()
    c.phase = "abort"
    assert _clock_update(c, NAN).phase == "abort"
    c = E.ExcursionClock()
    assert _clock_update(c, BIG).phase == "weave"
    c = E.ExcursionClock()
    _clock_update(c, 1.0)
    assert abs(c.phase_t - 1.0) < 1e-12
    ok("e4_clock_nan_dt")


def e5_targets_bad_width() -> None:
    for lw in (NAN, INF, -INF, BIG, -BIG):
        assert E.targets_for("weave", 1, lw, speed_mps=10.0) is None, lw
        assert E.targets_for("lane_change", 1, 3.5, road_width_m=lw, speed_mps=10.0) is None, lw
    assert E.targets_for("weave", 1, None, speed_mps=10.0) is not None
    assert E.targets_for("weave", 1, 3.5, speed_mps=10.0) is not None
    ok("e5_targets_bad_width")


def e6_gap_bounds_bigint() -> None:
    assert raises(ValueError, E.excursion_gap_bounds, BIG, BIG)
    assert raises(ValueError, E.excursion_gap_bounds, 1.0, BIG)
    assert raises(ValueError, E.excursion_gap_bounds, NAN, 10.0)
    assert raises(ValueError, E.excursion_gap_bounds, "x", 10.0)
    assert E.excursion_gap_bounds(0, 0) == (0.0, 0.0)
    ok("e6_gap_bounds_bigint")


def e7_commands_nonfinite_speed() -> None:
    for sp in (NAN, INF, -INF, BIG):
        cmds = E.excursion_commands(sp, "cruise", 1)
        assert "ai.setSpeed(0.0)" in cmds, (sp, cmds)
    assert "ai.setSpeed(7.5)" in E.excursion_commands(7.5, "cruise", 1)
    assert "ai.setSpeed(-1.0)" in E.excursion_commands(-1.0, "cruise", 1)
    ok("e7_commands_nonfinite_speed")


# ---------------------------------------------------------------- tech watchdog
def t1_port_closed_bad_timeout() -> None:
    for t in (NAN, INF, BIG):
        with time_limit(5.0):
            assert T.wait_port_closed(lambda: True, timeout_s=t, poll_s=0.01, log=NOLOG) is False, t
        with time_limit(5.0):
            # NaN timeout is rejected before the first port check (conservative False)
            want = t == t
            assert T.wait_port_closed(lambda: False, timeout_s=t, poll_s=0.01, log=NOLOG) is want, t
    with time_limit(5.0):
        assert T.wait_port_closed(lambda: True, timeout_s=0.05, poll_s=0.01, log=NOLOG) is False
    assert T.wait_port_closed(lambda: False, timeout_s=1.0, log=NOLOG) is True
    ok("t1_port_closed_bad_timeout")


def _fail_hello() -> Any:
    raise RuntimeError("no hello")


def t2_hello_bad_timeout() -> None:
    for t in (INF, BIG, NAN, 0.05):
        with time_limit(5.0):
            r = T.wait_tech_hello(listening_fn=lambda: True, hello_fn=_fail_hello, close_fn=NOLOG,
                                  timeout_s=t, poll_s=0.01, log=NOLOG)
        assert r is False, t
        with time_limit(5.0):
            r = T.wait_tech_hello(listening_fn=lambda: False, hello_fn=lambda: object(), close_fn=NOLOG,
                                  timeout_s=t, poll_s=0.01, log=NOLOG)
        assert r is False, t
    r = T.wait_tech_hello(listening_fn=lambda: True, hello_fn=lambda: object(), close_fn=NOLOG,
                          timeout_s=INF, log=NOLOG)
    real_mono = time.monotonic
    time.monotonic = lambda: 100.0  # frozen clock: deadline == now exactly
    try:
        with time_limit(5.0):
            assert T.wait_port_closed(lambda: True, timeout_s=0.0, poll_s=0.01, log=NOLOG) is False
        with time_limit(5.0):
            assert T.wait_tech_hello(listening_fn=lambda: False, hello_fn=lambda: object(), close_fn=NOLOG,
                                     timeout_s=0.0, poll_s=0.01, log=NOLOG) is False
    finally:
        time.monotonic = real_mono
    with time_limit(5.0):  # timeout 0: remaining <= 0 ends after one poll
        assert T.wait_tech_hello(listening_fn=lambda: False, hello_fn=lambda: object(), close_fn=NOLOG,
                                 timeout_s=0.0, poll_s=0.01, log=NOLOG) is False
    with time_limit(5.0):
        assert T.wait_port_closed(lambda: True, timeout_s=0.0, poll_s=0.01, log=NOLOG) is False
    assert r is True  # a real Hello still counts
    # The Hello wait runs until its deadline: a port that starts listening with 0.5 s left
    # (remaining in (0, 1]) is still answered. Simulated clock, no real sleeping.
    real_mono, real_sleep = time.monotonic, time.sleep
    clk = [100.0]
    time.monotonic = lambda: clk[0]
    time.sleep = lambda d: clk.__setitem__(0, clk[0] + d)
    try:
        with time_limit(5.0):
            r = T.wait_tech_hello(listening_fn=lambda: clk[0] >= 102.5, hello_fn=lambda: object(),
                                  close_fn=NOLOG, timeout_s=3.0, poll_s=0.1, log=NOLOG)
        assert r is True, "hello ready at 2.5 s of a 3.0 s timeout must succeed"
        clk[0] = 100.0
        with time_limit(5.0):
            r = T.wait_tech_hello(listening_fn=lambda: clk[0] >= 103.5, hello_fn=lambda: object(),
                                  close_fn=NOLOG, timeout_s=3.0, poll_s=0.1, log=NOLOG)
        assert r is False and clk[0] <= 103.0 + 0.1 + 1e-6, ("hello past the deadline", r, clk[0])
    finally:
        time.monotonic, time.sleep = real_mono, real_sleep
    ok("t2_hello_bad_timeout")


def t3_clip_reason_malformed() -> None:
    d = Path(tempfile.mkdtemp())
    cases = {
        '{"stop_reason": "session_open_failed"}': "session_open_failed",
        '{"stop_reason": "level_load_failed"}': "level_load_failed",
        '{"stop_reason": "done"}': None,
        "[]": None, "null": None, "5": None, '"x"': None, "{bad": None,
        '{"stop_reason": ["session_open_failed"]}': None,
        '{"stop_reason": {"a": 1}}': None,
    }
    for content, want in cases.items():
        p = d / "c"
        p.mkdir(exist_ok=True)
        (p / "collect.json").write_text(content)
        assert T.clip_tech_fail_reason(p) == want, content
    ok("t3_clip_reason_malformed")


# ---------------------------------------------------------------- boundary values / contracts (mutation kills)
def boundary_values_and_contracts() -> None:
    # is_tipped thresholds are strict (main contract)
    assert L.is_tipped(0.0, L.TIP_UP_Z) is False
    assert L.is_tipped(0.0, L.TIP_UP_Z - 1e-9) is True
    assert L.is_tipped(0.3) is False and L.is_tipped(-0.3) is False
    assert L.is_tipped(0.5, None, 0.5) is False
    assert L.bad_row_reasons([{"i": 0, "dt_s": 0.1, "ego": {"speed_mps": 5.0, "dir": [1, 0, L.TIP_Z]}}]) == {}
    # _bad_num: strings / None / odd objects keep main behaviour
    assert L._bad_num("x") is False and L._bad_num(None) is False and L._bad_num(object()) is False
    assert L._bad_num(NAN) is True and L._bad_num(BIG) is True and L._bad_num(5.0) is False
    g = L.YieldGuard(min_yield=0.5)
    assert raises(ValueError, g.update, 0.1, "x", True, False)
    # wait_for_stable_rate bad-clock tuple, exact
    c = _ConstClk(NAN)
    assert L.wait_for_stable_rate(lambda: True, now=c.now, sleep=c.sleep) == (False, 0.0, 0.0, NAN, 0, False)

    class _LateNan(_StepClk):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def now(self) -> float:
            self.n += 1
            return NAN if self.n > 3 else self.t
    c2 = _LateNan()
    with time_limit(5.0):
        r = L.wait_for_stable_rate(lambda: True, now=c2.now, sleep=c2.sleep)
    assert r[0] is False and r[4] >= 1 and r[5] is True, r
    # cam_ready timeout: probe never ready -> False after cam_ready_timeout_s
    c3 = _StepClk()
    r = L.wait_for_stable_rate(lambda: False, now=c3.now, sleep=c3.sleep, cam_ready_timeout_s=2.0, timeout_s=60.0)
    assert r[0] is False and r[5] is False and 2.0 <= r[1] < 3.0, r
    c3 = _StepClk()
    with time_limit(5.0):
        r = L.wait_for_stable_rate(lambda: False, now=c3.now, sleep=c3.sleep, cam_ready_timeout_s=0.0, timeout_s=60.0,
                                   period_s=0.0)
    assert r[0] is False and r[4] == 1, r  # >= : a 0 s camera timeout gives up on the first poll
    # cam ready timeout not reached when probe succeeded
    c4 = _StepClk()
    r = L.wait_for_stable_rate(lambda: True, now=c4.now, sleep=c4.sleep, cam_ready_timeout_s=0.5)
    assert r[0] is True, r
    # ImpactWatch dt bounds inclusive
    for dt in (L.IMPACT_DT_MIN_S, L.IMPACT_DT_MAX_S):
        w = L.ImpactWatch()
        w.update(0.1, 10.0)
        assert w.update(dt, 0.0) is not None, dt
    w = L.ImpactWatch()
    w.update(0.1, 10.0)
    assert w.update(L.IMPACT_DT_MIN_S / 2, 0.0) is None
    # stall thresholds strict: speed == STALL_SPEED_MPS is moving
    w = L.ImpactWatch()
    w.update(0.1, 10.0)
    w.update(0.1, 0.0)
    for _ in range(25):
        w.update(0.1, L.STALL_SPEED_MPS)
    assert w.should_respawn() is False and w.stall_s == 0.0
    assert _stall_after(L.STALL_SPEED_MPS) == ""
    lv = L.Liveness()
    lv.update(0.1, 5.0, 0.0, 0.0, ai_should_move=True)
    assert lv.update(0.1, 5.0, 0.0, L.DAMAGE_SPIKE, ai_should_move=True) == "damage"
    # YieldGuard: window floor 1.0 s, speed == moving threshold counts, dt None counts 0
    assert L.YieldGuard(min_yield=0.5, window_s=0.5).window_s == 1.0
    assert L.YieldGuard(min_yield=0.5, window_s=1.5).window_s == 1.5
    g = L.YieldGuard(min_yield=0.5)
    g.update(0.1, L.LIVE_YIELD_MOVING_MPS, False, False)
    assert len(g.rows) == 1
    g = L.YieldGuard(min_yield=0.5)
    g.update(0.25, 5.0, True, False)
    g.update(None, 5.0, True, False)
    assert abs(g.moving_s - 0.25) < 1e-12, g.moving_s
    # _dir_z reads component 2; bigint sign preserved
    assert L._dir_z({"dir": [0.1, 0.2, BIG]}) == INF
    assert L._dir_z({"dir": [0.1, 0.2, -BIG]}) == -INF
    assert L._num(-BIG) == -INF and L._num(BIG) == INF
    # bad rows: finite dt accumulates exactly (12 x 1.0 s > 10 s)
    rows = [{"i": i, "dt_s": 1.0, "ego": {"speed_mps": 0.0, "dir": [1, 0, 0]}} for i in range(12)]
    assert len(L.bad_row_reasons(rows)) == 12
    rows = [{"i": i, "dt_s": 1.0, "ego": {"speed_mps": 0.0, "dir": [1, 0, 0]}} for i in range(10)]
    assert L.bad_row_reasons(rows) == {}

    # excursion: unsafe_reason thresholds (main contract)
    assert _unsafe(offset_m=5.0, lane_width_m=-BIG) == "road_edge"  # bigint width: unknown -> unsafe
    kw = dict(phase="weave", road_offset_m=BIG, road_width_m=7.0)
    assert _unsafe(**kw) == "road_edge"
    assert _unsafe(phase="weave", road_offset_m=1.0, road_width_m=BIG) == "road_edge"
    assert _unsafe(offset_m=3.5 * 0.5 + E.EDGE_M) == ""
    assert _unsafe(offset_m=5.0, lane_width_m=0.0) == ""  # zero lane width is not checked (main)
    assert _unsafe(offset_m=5.0, lane_width_m=-1.0) == ""
    assert _unsafe(offset_m=3.5 * 0.5 + E.EDGE_M + 1e-9) == "road_edge"
    assert _unsafe(heading_rad=E._deg(20.0), phase="weave") == ""
    assert _unsafe(heading_rad=E._deg(20.0) + 1e-9, phase="weave") == "heading"
    assert E.body_past_paint_edge((BIG, 1.5), 0.9) is True
    assert E.body_past_paint_edge((-1.5, -BIG), 0.9) is True
    # negative bigint dt is 0, as a negative dt
    c = E.ExcursionClock()
    _clock_update(c, -BIG)
    assert c.phase_t == 0.0
    # targets_for defaults
    assert E.targets_for("weave", 1, 0.0, speed_mps=10.0) == E.targets_for("weave", 1, 3.5, speed_mps=10.0)
    assert E.targets_for("lane_change", 1, None, speed_mps=10.0) == (3.5, E.targets_for("lane_change", 1, 3.5, speed_mps=10.0)[1])
    assert E.targets_for("lane_change", 1, 0.0, speed_mps=10.0)[0] == 3.5
    assert E.targets_for("weave", 1, None, lanes=2, speed_mps=10.0) == (0.55, E.targets_for("weave", 1, None, lanes=2, speed_mps=10.0)[1])
    assert E.targets_for("weave", 1, 0.0, lanes=2, speed_mps=10.0)[0] == 0.55
    assert E.targets_for("weave", 1, None, road_width_m=0.0, speed_mps=10.0) == E.targets_for("weave", 1, None, speed_mps=10.0)
    assert E.targets_for("weave", 1, None, road_width_m=-BIG, speed_mps=10.0) is None
    t35 = E.targets_for("recover", 1, None, road_width_m=None, speed_mps=10.0)
    assert t35 == E.targets_for("recover", 1, 3.5, road_width_m=7.0, speed_mps=10.0)
    # subnormal speed: no crash, plan as for a ~0 speed
    assert E.weave_plan(1e-200, 1.0) == E.weave_plan(1e-150, 1.0)
    # Non-float real scalars (numpy, Decimal, bool) go through the same guards as float / int.
    import decimal
    scalar_nans = [decimal.Decimal("NaN")]
    scalar_infs = [decimal.Decimal("Infinity")]
    finite_same = [(decimal.Decimal("5"), 5.0), (decimal.Decimal("0.5"), 0.5), (True, 1.0), (False, 0.0)]
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        scalar_nans += [np.float16("nan"), np.float32("nan"), np.float64("nan")]
        scalar_infs += [np.float32("inf"), np.float64("inf")]
        finite_same += [(np.float32(5.0), 5.0), (np.float16(0.5), 0.5), (np.int64(5), 5.0),
                        (np.uint64(5), 5.0), (np.bool_(True), 1.0)]
    for v in scalar_nans + scalar_infs:
        assert L._bad_num(v) is True, repr(v)
        assert L.is_tipped(0.0, v) is True, repr(v)
        assert L.car_is_driving(v, 0.0) is False, repr(v)
        lv = L.Liveness()
        for _ in range(3):
            lv.update(0.1, v, 0.0, 0.0, ai_should_move=True)
        assert lv.slow_s > 0.0, repr(v)
        g = L.YieldGuard(min_yield=0.5)
        g.update(0.1, v, False, False)
        assert len(g.rows) == 0, repr(v)
    for v in scalar_nans:
        assert L.is_tipped(v) is True, repr(v)
        sw = L.SettleWindow()
        sw.start(0.0)
        assert sw.active(v) is True, repr(v)
        bd = B.BoundaryDefer("segment")
        assert bd.hold(0.0, "weave") is True
        assert bd.hold(v, "weave") is True and bd.pending() is True, repr(v)
    for v, f in finite_same:
        assert L._bad_num(v) is False, repr(v)
        assert L.is_tipped(0.0, v) == L.is_tipped(0.0, f), repr(v)
        assert L.car_is_driving(v, 0.0) == L.car_is_driving(f, 0.0), repr(v)
        assert E._speed(v) == E._speed(f), repr(v)
        assert E.weave_plan(v, 0.5) == E.weave_plan(f, 0.5), repr(v)
        assert _unsafe(offset_m=v) == _unsafe(offset_m=f), repr(v)
    ok("boundary_values_and_contracts")


# ---------------------------------------------------------------- seeded fuzz + properties
BAD = (NAN, INF, -INF, BIG, -BIG)


def _finite_or_none(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isfinite(x))


def seeded_fuzz() -> None:
    rng = random.Random(SEED)
    pool_f = [0.0, -0.0, 0.1, 1.0, 5.0, -3.0, 30.0]
    for _ in range(3000):
        sp = rng.choice(pool_f + list(BAD) + [None])
        dt = rng.choice([0.0, 0.1, 1.0, -1.0] + list(BAD))
        # Liveness: a non-finite speed while stalled accumulates; never raises on BAD values
        lv = L.Liveness()
        r = lv.update(dt, sp, rng.choice([0.0, NAN, None]), rng.choice([0.0, NAN, INF]), ai_should_move=True)
        assert r in ("", "tipped", "damage", "stationary"), r
        assert lv.slow_s >= 0.0
        # car_is_driving never True for non-finite speed
        if sp is None or abs(sp) > 10 ** 308 or not math.isfinite(sp):
            assert L.car_is_driving(sp, 0.0) is False, sp
        # ImpactWatch stall never negative
        w = L.ImpactWatch()
        w.update(0.1, 10.0)
        w.update(dt, sp)
        assert w.stall_s >= 0.0
        # YieldGuard window sums stay finite
        g = L.YieldGuard(min_yield=0.5)
        g.update(dt, sp, rng.random() < 0.5, False)
        assert math.isfinite(g.moving_s) and math.isfinite(g.valid_s)
        # excursion speeds never raise on BAD
        assert _finite_or_none(E._speed(sp))
        # commands never carry nan/inf
        for cmd in E.excursion_commands(0.0 if sp is None else sp, "cruise", 1):
            assert "nan" not in cmd and "inf" not in cmd, cmd
    ok("seeded_fuzz", "3000 draws seed=%d" % SEED)


def hypothesis_properties() -> None:
    cfg: dict[str, Any] = dict(derandomize=True, deadline=None, database=None)
    if _HAS_HYPOTHESIS:
        cfg["suppress_health_check"] = list(HealthCheck)
    finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
    nonfinite = st.sampled_from([NAN, INF, -INF])
    bigint = st.sampled_from([BIG, -BIG])
    anyspeed = st.one_of(st.none(), finite, nonfinite, bigint)

    @settings(max_examples=300, **cfg)
    @given(dz=st.one_of(st.none(), finite, nonfinite), up=st.one_of(st.none(), finite, nonfinite, bigint))
    def tipped_nonfinite_is_tipped(dz: Any, up: Any) -> None:
        if up is not None and abs(up) > 1e308 and up != -INF:
            assert L.is_tipped(dz, up) is True
        if up is None and dz is not None and dz != dz:
            assert L.is_tipped(dz) is True

    @settings(max_examples=300, **cfg)
    @given(sp=anyspeed, dt=st.floats(min_value=0.01, max_value=2.0))
    def liveness_stall_monotone(sp: Any, dt: float) -> None:
        lv = L.Liveness()
        prev = 0.0
        for _ in range(5):
            lv.update(dt, sp, 0.0, 0.0, ai_should_move=True)
            assert lv.slow_s >= prev
            prev = lv.slow_s
        moving = sp is not None and abs(sp) <= 1e308 and math.isfinite(float(sp)) and float(sp) >= L.STALL_SPEED_MPS
        if moving:
            assert lv.slow_s == 0.0
        else:
            assert lv.slow_s > 0.0

    @settings(max_examples=200, **cfg)
    @given(now=st.one_of(finite, nonfinite, bigint), why=st.sampled_from(["weave", "settle", ""]))
    def boundary_hold_never_raises(now: Any, why: str) -> None:
        d = B.BoundaryDefer("segment")
        quiet(d.hold, 0.0, "weave")
        r = quiet(d.hold, now, why)
        assert isinstance(r, bool)
        if isinstance(now, float) and now != now:
            assert r is True and d.pending()

    @settings(max_examples=200, **cfg)
    @given(dt=st.one_of(finite, nonfinite, bigint), ph=st.sampled_from(["cruise", "weave", "lane_change", "recover", "abort"]))
    def clock_never_raises(dt: Any, ph: str) -> None:
        c = E.ExcursionClock()
        c.phase = ph
        e = _clock_update(c, dt)
        assert e.phase in E.PHASES
        assert math.isfinite(c.phase_t)

    @settings(max_examples=200, **cfg)
    @given(sp=anyspeed, room=st.one_of(finite, nonfinite, bigint))
    def weave_plan_finite(sp: Any, room: Any) -> None:
        plan = E.weave_plan(sp, room)
        if abs(room) > 1e308:
            assert plan is None
        if plan is not None:
            assert math.isfinite(plan[0]) and math.isfinite(plan[1]) and plan[0] >= E.WEAVE_AMP_LO_M - 1e-9

    tipped_nonfinite_is_tipped()
    liveness_stall_monotone()
    boundary_hold_never_raises()
    clock_never_raises()
    weave_plan_finite()
    ok("hypothesis_properties", "300+300+200+200+200 examples, derandomize=True")


def budgets_and_imports(started: float) -> None:
    rss = _peak_rss_gb()
    elapsed = time.time() - started
    assert rss < RSS_BUDGET_GB, rss
    assert elapsed < TIME_BUDGET_S, elapsed
    assert "beamngpy" not in sys.modules, "beamngpy imported"
    ok("budgets_and_imports", "peak RSS %.3f GB, %.2fs, beamngpy not imported" % (rss, elapsed))


# ---------------------------------------------------------------- R2 review regressions
def r2_unknown_road_geometry() -> None:
    import decimal
    bad: list[Any] = [NAN, INF, -INF, BIG, -BIG, "nan", "inf", "-inf", decimal.Decimal("NaN"),
                      decimal.Decimal("Infinity")]
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        bad += [np.float16("nan"), np.float32("nan"), np.float64("nan"), np.float32("inf")]
    for ph in ("weave", "lane_change", "recover"):
        for v in bad:
            for road in (dict(road_offset_m=v, road_width_m=7.0),
                         dict(road_offset_m=0.0, road_width_m=v),
                         dict(road_offset_m=50.0, road_width_m=v)):
                got = _unsafe(phase=ph, **road)
                assert got == "road_edge", (ph, road, got)
        for v in (NAN, INF, -INF):
            c = E.ExcursionClock()
            c.phase = ph
            e = _clock_update(c, 0.1, road_offset_m=v, road_width_m=7.0)
            assert e.phase == "abort" and e.reason == "road_edge", (ph, v, e)
        # Known geometry keeps the paved-edge threshold; absent road info keeps the fallback.
        assert _unsafe(phase=ph, road_offset_m=4.5, road_width_m=7.0) == ""
        assert _unsafe(phase=ph, road_offset_m=4.6, road_width_m=7.0) == "road_edge"
        for width in (0.0, -1.0):
            assert _unsafe(phase=ph, road_offset_m=50.0, road_width_m=width) == ""
        assert _unsafe(phase=ph, road_offset_m="x", road_width_m=7.0) == ""
        assert _unsafe(phase=ph, road_offset_m=0.0, road_width_m="x") == ""
        assert _unsafe(phase=ph, road_offset_m=None, road_width_m=NAN) == ""
        assert _unsafe(phase=ph, road_offset_m=NAN, road_width_m=None) == ""
        assert _unsafe(phase=ph, offset_m=3.0, road_offset_m=0.0, road_width_m=7.0, lane_width_m=None) == ""
    for ph in ("cruise", "weave", "lane_change", "recover"):
        for v in bad:
            for off in (0.0, 5.0, -5.0):
                assert _unsafe(phase=ph, offset_m=off, lane_width_m=v) == "road_edge", (ph, off, v)
            missing_off = "road_edge" if type(v) is int else ""  # bigint widths already failed closed at conversion
            assert _unsafe(phase=ph, offset_m=None, lane_width_m=v) == missing_off, (ph, type(v))
        assert _unsafe(phase=ph, offset_m=5.0, lane_width_m=None) == ""
        assert _unsafe(phase=ph, offset_m=5.0, lane_width_m=0.0) == ""
        assert _unsafe(phase=ph, offset_m=5.0, lane_width_m=-1.0) == ""
        assert _unsafe(phase=ph, offset_m=1.0, lane_width_m=3.5) == ""
        assert _unsafe(phase=ph, offset_m=5.0, lane_width_m=3.5) == "road_edge"
    ok("r2_unknown_road_geometry")


def r2_remaining_bigint_overflow() -> None:
    for v in (BIG, -BIG, INF, -INF):
        c = E.ExcursionClock()
        c.phase = "recover"
        c.phase_t = 1.0
        e = _clock_update(c, 0.1, offset_m=v, road_offset_m=0.0, road_width_m=7.0)
        assert e.phase == "recover" and c._saw_offset is True and abs(c.phase_t - 1.1) < 1e-12, c.__dict__
        e = _clock_update(c, 0.1, offset_m=0.0, road_offset_m=0.0, road_width_m=7.0)
        assert e.phase == "cruise", e
        c = E.ExcursionClock()
        c.phase = "recover"
        c.phase_t = E.RECOVER_S
        e = _clock_update(c, 0.1, offset_m=v, road_offset_m=0.0, road_width_m=7.0)
        assert e.phase == "cruise", e
    c = E.ExcursionClock()
    c.phase = "recover"
    _clock_update(c, 0.1, offset_m=None, road_offset_m=0.0, road_width_m=7.0)
    assert c.phase == "recover" and c._saw_offset is False
    for off in (-0.5, 0.5):
        c = E.ExcursionClock()
        c.phase = "recover"
        _clock_update(c, 0.1, offset_m=off, road_offset_m=0.0, road_width_m=7.0)
        assert c.phase == "recover" and c._saw_offset is True
        _clock_update(c, 0.1, offset_m=-0.1, road_offset_m=0.0, road_width_m=7.0)
        assert c.phase == "cruise"

    for closed in (False, True):
        for fallback in (False, True):
            for clock, expected in ((-BIG, -INF), (-INF, -INF), (1.23456, 1.235)):
                w = L.SettleWindow()
                w.start(0.0)
                if closed:
                    w.close()
                if fallback:
                    w.done_s0 = None
                row: dict[str, Any] = {}
                assert w.stamp(row, clock, 1.0, 0) is True
                assert row["settle"] is True
                assert row["settle_window"]["done_s1"] == expected, row
                assert row["settle_window"]["done_s0"] == (expected if fallback else 0.0), row
                assert w.summary()[0]["done_s1"] == (0.0 if closed else expected), w.summary()
                assert w.active(1.0) is True

    for at in (1, 2, 3, 4, 5):
        for v in (BIG, -BIG, NAN, INF, -INF):
            calls = [0]
            sleeps: list[float] = []

            def now() -> float:
                calls[0] += 1
                assert calls[0] <= 10, "broken clock kept polling"
                return v if calls[0] == at else (calls[0] - 1) * 0.1

            with time_limit(5.0):
                r = L.wait_for_stable_rate(lambda: True, now=now, sleep=sleeps.append, hold_s=0.0)
            polls = 0 if at <= 2 else 1
            assert calls[0] == at, (at, calls, r)
            assert r[0] is False and r[1:3] == (0.0, 0.0) and r[4:] == (polls, polls == 1), (at, r)
            if at == 1:
                assert not L._is_finite(r[3]), r
            else:
                assert r[3] == 0.0, r
            if at <= 3:
                assert sleeps == [], (at, sleeps)

    for at in (3, 4, 5):
        calls2 = [0]
        step_args: list[float] = []

        def now2() -> float:
            calls2[0] += 1
            assert calls2[0] <= 10
            return BIG if calls2[0] == at else (calls2[0] - 1) * 0.1

        def step(elapsed: float) -> float:
            step_args.append(elapsed)
            return 0.0

        r = L.wait_for_stable_rate(lambda: False, now=now2, sleep=NOLOG, step_sleep=step)
        assert r == (False, 0.0, 0.0, 0.0, 1, False), (at, r)
        assert calls2[0] == at
        assert len(step_args) == (0 if at == 3 else 1), (at, step_args)

    c0 = _StepClk()
    r = L.wait_for_stable_rate(lambda: True, now=c0.now, sleep=c0.sleep)
    assert r[0] is True and all(math.isfinite(x) for x in r[1:4]), r
    c = E.ExcursionClock()
    c.phase = "recover"
    _clock_update(c, 0.1, offset_m=0.5, road_offset_m=0.0, road_width_m=7.0)
    _clock_update(c, 0.1, offset_m=None, road_offset_m=0.0, road_width_m=7.0)
    assert c.phase == "recover" and c._saw_offset is True
    ok("r2_remaining_bigint_overflow")


def r2_bad_rows_nonfinite_speed() -> None:
    def rows(speed: Any, n: int = 12) -> list[dict[str, Any]]:
        return [{"i": i, "dt_s": 1.0, "ego": {"speed_mps": speed, "dir": [1, 0, 0]}} for i in range(n)]

    for v in (NAN, INF, -INF, BIG, -BIG, "nan", "inf", "-inf", 0.0, -1.0):
        assert L.bad_row_reasons(rows(v)) == {i: "stationary" for i in range(12)}, repr(v)[:40]
        assert L.bad_row_reasons(rows(v, 10)) == {}, repr(v)[:40]
    for v in (1.0, 5.0, "5.0", None, False, "x"):
        assert L.bad_row_reasons(rows(v)) == {}, v
    legacy = [{"i": i, "dt_s": 1.0, "ego": {"dir": [1, 0, 0]}} for i in range(12)]
    assert L.bad_row_reasons(legacy) == {}
    interrupted = rows(0.0, 10) + [{"i": 10, "dt_s": 1.0, "ego": {"speed_mps": 5.0}}] + rows(0.0, 10)
    assert L.bad_row_reasons(interrupted) == {}
    lines = L.motion_issue_lines(rows(NAN))
    assert lines == ["stationary i=0-11 12.0s"], lines
    ok("r2_bad_rows_nonfinite_speed")


def r2_wait_initial_nonfinite_clock() -> None:
    for v in (NAN, INF, -INF):
        calls = [0]
        probes = [0]

        def now() -> float:
            calls[0] += 1
            assert calls[0] <= 200, "clock kept polling"
            return v if calls[0] == 1 else calls[0] * 0.1

        def probe() -> bool:
            probes[0] += 1
            return True

        with time_limit(5.0):
            r = L.wait_for_stable_rate(probe, now=now, sleep=NOLOG)
        assert r == (False, 0.0, 0.0, v, 0, False), r
        assert calls[0] == 1 and probes[0] == 0, (calls, probes)

        calls[0] = 0
        def now_tick() -> float:
            calls[0] += 1
            assert calls[0] <= 200, "clock kept polling"
            return v if calls[0] == 2 else calls[0] * 0.1

        r = L.wait_for_stable_rate(probe, now=now_tick, sleep=NOLOG, hold_s=0.0)
        assert r == (False, 0.0, 0.0, 0.1, 0, False), r
        assert calls[0] == 2 and probes[0] == 0
    ok("r2_wait_initial_nonfinite_clock")


def r2_boundary_initial_nan_clock() -> None:
    d = B.BoundaryDefer("segment")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert d.hold(NAN, "weave") is True
        for t in (1.0, 31.0, 100.0):
            assert d.hold(t, "weave") is True and d.pending(), t
            assert d.hold(t, "") is True and d.pending(), t
    assert buf.getvalue() == "collect boundary_defer segment:weave 0.0\n", buf.getvalue()
    assert d.waited_s == 0.0
    d.clear()
    assert d.pending() is False
    assert quiet(d.hold, 100.0, "weave") is True
    assert quiet(d.hold, 101.0, "") is False and d.waited_s == 1.0
    ok("r2_boundary_initial_nan_clock")


def r2_paint_unknown_half_width() -> None:
    import decimal
    for hw in (NAN, decimal.Decimal("NaN")):
        assert E.body_past_paint_edge((-1.5, 1.5), hw) is True
        assert _unsafe(phase="weave", half_width_m=hw, paint_lane=(-1.5, 1.5)) == "lane_edge"
    assert E.body_past_paint_edge((-1.5, 1.5), 0.9) is False
    assert _unsafe(phase="weave", half_width_m=0.9, paint_lane=(-1.5, 1.5)) == ""
    ok("r2_paint_unknown_half_width")


def r2_active_negative_bigint_dt() -> None:
    for ph in ("weave", "lane_change", "recover"):
        for dt in (-BIG, -1.0, 0.0):
            c = E.ExcursionClock()
            c.phase = ph
            c.phase_t = 1.0
            e = _clock_update(c, dt)
            assert e.phase == ph and c.phase == ph and c.phase_t == 1.0, (ph, dt if abs(dt) < 2 else "-BIG", e)
        c = E.ExcursionClock()
        c.phase = ph
        c.phase_t = 1.0
        _clock_update(c, 0.5)
        assert c.phase == ph and c.phase_t == 1.5
        c = E.ExcursionClock()
        c.phase = ph
        c.phase_t = 1.0
        _clock_update(c, BIG)
        assert c.phase != ph, (ph, c.phase)
    ok("r2_active_negative_bigint_dt")


def r2_yield_nonfinite_numeric_strings() -> None:
    for v in ("nan", "NaN", "inf", "+inf", "-inf", " Infinity ", "1e999", " -1e999 ",
              b"nan", b"inf", b"-inf", bytearray(b"nan")):
        assert L._bad_num(v) is True, v
        g = L.YieldGuard(min_yield=0.5)
        for _ in range(200):
            assert g.update(0.5, v, False, False) is False, v
        assert len(g.rows) == 0 and g.moving_s == 0.0 and g.valid_s == 0.0, v
    for v in ("5.0", "1.0", b"5.0", b"1.0"):
        assert L._bad_num(v) is False, v
        g = L.YieldGuard(min_yield=0.5)
        result = False
        for _ in range(200):
            result = g.update(0.5, v, False, False)
        assert result is True and g.moving_s == 60.0, (v, result, g.moving_s)
    for v in ("0.2", b"0.2"):
        assert L._bad_num(v) is False
        g = L.YieldGuard(min_yield=0.5)
        assert g.update(0.5, v, False, False) is False and g.moving_s == 0.0
    for v in ("x", b"x", b"\xff"):
        assert L._bad_num(v) is False
        assert raises(ValueError, L.YieldGuard(min_yield=0.5).update, 0.1, v, True, False)
    ok("r2_yield_nonfinite_numeric_strings")


def r2_finite_boundaries_preserved() -> None:
    # Small positive widths are still known widths.
    assert _unsafe(phase="weave", road_offset_m=50.0, road_width_m=0.5) == "road_edge"
    assert _unsafe(phase="cruise", offset_m=0.5, lane_width_m=0.5) == "road_edge"
    assert _unsafe(phase="cruise", offset_m=-5.0, lane_width_m=3.5) == "road_edge"
    assert _unsafe(phase="cruise", offset_m=-0.5, lane_width_m=0.5) == "road_edge"

    c = E.ExcursionClock()
    c.phase = "recover"
    _clock_update(c, 0.1, offset_m=E.RECOVER_SEEN_M, road_offset_m=0.0, road_width_m=7.0)
    assert c.phase == "recover" and c._saw_offset is True
    _clock_update(c, 0.1, offset_m=0.3, road_offset_m=0.0, road_width_m=7.0)
    assert c.phase == "recover"
    _clock_update(c, 0.1, offset_m=-0.29, road_offset_m=0.0, road_width_m=7.0)
    assert c.phase == "cruise"

    # A clock that goes backwards clamps elapsed time to zero; absolute clock origin is irrelevant.
    cases = [
        ([100.0, 100.5, 101.0, 101.25, 101.5], 0.25, 0.5, 1.0 / 0.75, 1.5),
        ([100.0, 100.5, 100.0, 100.25, 99.0], 0.25, 0.0, 1000000.0, 0.0),
        ([100.0, 100.5, 99.0, 99.0, 99.0], 0.25, 0.0, 1000000.0, 0.0),
    ]
    for values, period, elapsed, hz, total in cases:
        it = iter(values)
        steps: list[float] = []

        def step(e: float) -> float:
            steps.append(e)
            return 0.0

        r = L.wait_for_stable_rate(lambda: True, now=lambda: next(it), sleep=NOLOG,
                                   step_sleep=step, hold_s=0.0, min_hz=0.0, period_s=period)
        assert r == (True, total, hz, 100.0, 1, True), (values, r)
        assert steps == [elapsed], (values, steps)
        it = iter(values)
        sleeps: list[float] = []
        r = L.wait_for_stable_rate(lambda: True, now=lambda: next(it), sleep=sleeps.append,
                                   hold_s=0.0, min_hz=0.0, period_s=period)
        assert r == (True, total, hz, 100.0, 1, True), (values, r)
        assert sleeps == ([period - elapsed] if elapsed < period else []), (values, sleeps)
    ok("r2_finite_boundaries_preserved")


TESTS = [
    l1_tipped_unknown_orientation,
    l2_bigint_no_overflow,
    l3_car_is_driving_nonfinite,
    l4_liveness_nonfinite_speed_is_stall,
    l5_liveness_nan_dt,
    l6_liveness_nan_damage,
    l8_impact_nonfinite_speed,
    l9_yield_nonfinite_speed,
    l10_settle_nan_clock,
    l11_bad_rows,
    l12_wait_for_stable_rate_bad_clock,
    b1_boundary_nan_clock,
    b2_carry_over,
    e1_bigint_speed,
    e2_weave_plan_room,
    e3_unsafe_reason_nan,
    e4_clock_nan_dt,
    e5_targets_bad_width,
    e6_gap_bounds_bigint,
    e7_commands_nonfinite_speed,
    t1_port_closed_bad_timeout,
    t2_hello_bad_timeout,
    t3_clip_reason_malformed,
    r2_unknown_road_geometry,
    r2_remaining_bigint_overflow,
    r2_bad_rows_nonfinite_speed,
    r2_wait_initial_nonfinite_clock,
    r2_boundary_initial_nan_clock,
    r2_paint_unknown_half_width,
    r2_active_negative_bigint_dt,
    r2_yield_nonfinite_numeric_strings,
    r2_finite_boundaries_preserved,
    boundary_values_and_contracts,
    seeded_fuzz,
]


def main() -> None:
    started = time.time()
    for fn in TESTS:
        fn()
    _hyp(hypothesis_properties)
    budgets_and_imports(started)
    print("test_collect_watchdog_fuzz: %d/%d OK (%.2fs)" % (len(PASSED), len(PASSED), time.time() - started))


def test_collect_watchdog_fuzz() -> None:
    main()


if __name__ == "__main__":
    main()
