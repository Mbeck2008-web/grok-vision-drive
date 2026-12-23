#!/usr/bin/env python3
"""Planning safety fuzz + property tests for python/planning/speed.py and python/planning/corridor.py.

BREAKER method (swarm-4): invariants first, then Hypothesis (when installed), a seeded
deterministic fuzz (always) and extreme-value probes; every fixed bug is pinned.

python/planning/path_predictor.py is sha256-pinned (scripts/test_trainer2_stop_events.py
HAND_RULE_PINS) and is not changed by this branch; it is only exercised through the
corridor wrapper.

Fixed bugs pinned here (origin/main 95254d6d -> branch):
  S4  plan_speed: NaN / +-inf / 10**400 ego speed gave the cruise target (18.0), and a
      10**400 ego speed raised OverflowError in the warn / close-lead branches. Now 0.0.
  S5  plan_speed: NaN curvature failed abs(curv) > 1e-4 and was treated as straight
      (18.0); 10**400 curvature raised OverflowError. Now the tightest curve limit.
  S6  plan_speed: NaN ttc_lead failed ttc_lead < 4.0 and was treated as a far lead.
      Now capped like a close lead.
  S7  plan_speed: NaN / +-inf v_cap gave NaN / inf target, negative v_cap a negative
      target, 10**400 v_cap raised OverflowError. Now 0.0.
  C1  build_path_ego: non-finite lane points made the route NaN / -inf while
      from_planner stayed True. Now the no-route answer (empty, from_planner False).
  C2  build_path_ego: NaN / +-inf / negative path_width was echoed back. Now 0.0.
  C3  build_path_ego: 10**400 path_width / step / length_m / lane_conf / ego / lane
      point / cipv raised OverflowError. Now a finite, not-drivable or zero-width answer.

Runs without pytest (plain functions + __main__), ASCII-only output.
"""
from __future__ import annotations

import math
import os
import random
import struct
import sys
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

from python.planning.corridor import build_path_ego  # noqa: E402
from python.planning.speed import plan_speed  # noqa: E402

RSS_BUDGET_GB = 12.0
TIME_BUDGET_S = 600.0
NAN, INF = float("nan"), float("inf")
BIG = 10 ** 400
SEED = 20261222
PASSED: list[str] = []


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


def _bits(v: Any) -> bytes:
    return struct.pack("<d", v) if isinstance(v, float) else repr(v).encode("ascii", "replace")


def _lanes(n: int = 20) -> list[list[dict[str, float]]]:
    return [
        [{"x": -1.75, "y": float(i)} for i in range(n)],
        [{"x": 1.75, "y": float(i)} for i in range(n)],
    ]


def _sp(**kw: Any) -> Any:
    base: dict[str, Any] = dict(ego_speed_mps=10.0, curvature=0.0, ttc_lead=None, aeb="off")
    base.update(kw)
    return plan_speed(**base)


def _cor(**kw: Any) -> Any:
    base: dict[str, Any] = dict(lanes_bev=_lanes(), lane_conf=0.9, curvature=0.0, cipv=None, ego_speed_mps=10.0)
    base.update(kw)
    return build_path_ego(**base)


def _target_ok(t: Any) -> bool:
    return t is not None and isinstance(t, float) and math.isfinite(t) and t >= 0.0


def _corridor_issues(o: Any) -> list[str]:
    bad: list[str] = []
    for i, p in enumerate(o.path_ego):
        for c in ("x", "y", "z"):
            v = p.get(c)
            if v is not None and not math.isfinite(float(v)):
                bad.append("pt%d.%s" % (i, c))
    for k in ("path_width", "path_conf", "curvature"):
        if not math.isfinite(float(getattr(o, k))):
            bad.append(k)
    if o.path_width < 0.0:
        bad.append("path_width<0")
    return bad


def _is_no_route(o: Any) -> bool:
    return o.path_ego == [] and o.from_planner is False and o.path_conf == 0.35 and o.curvature == 0.0


# ------------------------------------------------------------------ speed regressions
def s4_nonfinite_ego_speed() -> None:
    for ego in (NAN, INF, -INF, BIG, -BIG):
        for aeb, ttc in (("off", None), ("warn", 2.0), ("off", 2.0), ("warn", None), ("brake", None)):
            o = _sp(ego_speed_mps=ego, aeb=aeb, ttc_lead=ttc)
            assert o.target_v == 0.0 and _target_ok(o.target_v), (ego, aeb, ttc, o)
            assert o.aeb == aeb and (o.ttc_lead is ttc or o.ttc_lead == ttc), o
    # ego None keeps main's contract: no target at all
    o = _sp(ego_speed_mps=None, ttc_lead=3.0)
    assert (o.target_v, o.ttc_lead, o.aeb) == (None, None, None), o
    # finite negative ego (reversing) is untouched: cruise target as on main
    assert _sp(ego_speed_mps=-5.0).target_v == 18.0
    ok("s4_nonfinite_ego_speed", "NaN/+-inf/+-10**400 ego -> target 0.0; None -> None")


def s5_nonfinite_curvature() -> None:
    for curv in (NAN, INF, -INF, BIG, -BIG):
        assert _sp(curvature=curv).target_v == 4.0, (curv, _sp(curvature=curv))
        assert _sp(curvature=curv, v_cap=3.0).target_v == 3.0, curv
        assert _sp(curvature=curv, v_cap=4.0).target_v == 4.0, curv
        assert _sp(curvature=curv, aeb="brake").target_v == 0.0, curv
        assert _sp(curvature=curv, aeb="warn", ttc_lead=2.0, ego_speed_mps=2.0).target_v == 2.0, curv
    # finite curvature keeps main's curve limit
    assert _sp(curvature=0.0).target_v == 18.0
    assert _sp(curvature=1e-4).target_v == 18.0  # boundary: not above 1e-4
    assert abs(_sp(curvature=0.01).target_v - math.sqrt(150.0)) < 1e-12
    assert _sp(curvature=1.0).target_v == 4.0
    ok("s5_nonfinite_curvature", "NaN/+-inf/+-10**400 curvature -> min(v_cap, 4.0)")


def s6_nan_ttc() -> None:
    assert _sp(ttc_lead=NAN).target_v == 8.5, _sp(ttc_lead=NAN)
    assert _sp(ttc_lead=NAN, ego_speed_mps=2.0).target_v == 3.0
    assert _sp(ttc_lead=NAN, curvature=1.0).target_v == 4.0
    assert _sp(ttc_lead=NAN, aeb="warn").target_v == 6.0
    # finite TTC keeps main: < 4.0 caps, >= 4.0 and +-inf do not
    assert _sp(ttc_lead=3.999).target_v == 8.5
    assert _sp(ttc_lead=4.0).target_v == 18.0
    assert _sp(ttc_lead=-INF).target_v == 8.5
    assert _sp(ttc_lead=INF).target_v == 18.0
    assert _sp(ttc_lead=BIG).target_v == 18.0
    o = _sp(ttc_lead=NAN)
    assert math.isnan(o.ttc_lead), o  # the reported TTC is passed through as on main
    ok("s6_nan_ttc", "NaN ttc -> close-lead cap max(3, 0.85*ego)")


def s7_bad_v_cap() -> None:
    for cap in (NAN, INF, -INF, -5.0, -1e-300, BIG, -BIG):
        for aeb, ttc in (("off", None), ("warn", 2.0), ("off", 2.0), ("brake", None)):
            for curv in (0.0, 0.05, NAN):
                o = _sp(v_cap=cap, aeb=aeb, ttc_lead=ttc, curvature=curv)
                assert o.target_v == 0.0, (cap, aeb, ttc, curv, o)
    # zero and finite positive caps keep main
    assert _bits(_sp(v_cap=0.0).target_v) == _bits(0.0)
    assert _bits(_sp(v_cap=-0.0).target_v) == _bits(-0.0)
    assert _sp(v_cap=5).target_v == 5.0
    assert _sp(v_cap=5.0, curvature=1.0).target_v == 4.0
    ok("s7_bad_v_cap", "NaN/+-inf/negative/+-10**400 v_cap -> 0.0; 0.0/-0.0 unchanged")


def speed_type_errors_unchanged() -> None:
    for kw, exc in (
        (dict(curvature=None), TypeError),
        (dict(curvature="x"), TypeError),
        (dict(v_cap=None), TypeError),
        (dict(ttc_lead="x"), TypeError),
    ):
        try:
            _sp(**kw)
        except exc:
            continue
        except Exception as e:  # noqa: BLE001
            raise AssertionError((kw, type(e).__name__))
        raise AssertionError((kw, "no error"))
    ok("speed_type_errors_unchanged", "non-numeric inputs raise as on main")


# ------------------------------------------------------------------ R2: numbers.Real scalars (Skeptic M1) + curve-limit boundary (m1, m2)
def _real_scalar_types() -> list[tuple[str, Any]]:
    """Scalar constructors whose results are numbers.Real but not all int / float.

    Fraction is stdlib, so it always runs; the numpy scalars run when numpy is
    importable (bare-stdlib runs skip them and still cover Fraction).
    """
    import fractions

    import decimal

    types_: list[tuple[str, Any]] = [("Fraction", fractions.Fraction), ("Decimal", decimal.Decimal),
                                     ("int", int), ("float", float)]
    try:
        import numpy as np
    except ImportError:
        return types_
    types_ += [("np.float16", np.float16), ("np.float32", np.float32), ("np.float64", np.float64),
               ("np.longdouble", np.longdouble), ("np.int32", np.int32), ("np.int64", np.int64)]
    return types_


def _scalar(ctor: Any, name: str, v: Any) -> Any:
    special = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf"), "sNaN": "sNaN"}
    if name == "Fraction":
        import fractions

        return fractions.Fraction(v) if isinstance(v, int) else fractions.Fraction(float(v))
    if name == "Decimal":
        import decimal

        return decimal.Decimal(v) if isinstance(v, str) else decimal.Decimal(repr(float(v)) if isinstance(v, float) else v)
    return ctor(special.get(v, v) if isinstance(v, str) else v)


def s_real_scalars_fail_closed() -> None:
    """M1: np.float16/np.float32/Fraction NaN / +-inf / negative caps must fail closed like float."""
    types_ = _real_scalar_types()
    combos = (("off", None), ("warn", 2.0), ("off", 2.0), ("brake", None))
    for name, ctor in types_:
        is_int = name == "int" or name.startswith("np.int")
        # Fraction cannot hold NaN / inf; ints cannot hold NaN
        bad = [] if (name == "Fraction" or is_int) else ["inf", "-inf", "nan"]
        if name == "Decimal":
            bad.append("sNaN")
        nan_ok = not is_int
        for b in bad:
            v = _scalar(ctor, name, b)
            for aeb, ttc in combos:
                o = _sp(ego_speed_mps=v, aeb=aeb, ttc_lead=ttc)
                assert o.target_v == 0.0 and _target_ok(o.target_v), (name, b, "ego", aeb, ttc, o)
                o = _sp(v_cap=v, aeb=aeb, ttc_lead=ttc)
                assert o.target_v == 0.0 and _target_ok(o.target_v), (name, b, "cap", aeb, ttc, o)
            if b in ("nan", "sNaN"):
                o = _sp(curvature=v)
                assert o.target_v == 4.0, (name, b, "curv", o)
                o = _sp(ttc_lead=v)
                assert o.target_v == 8.5, (name, b, "ttc", o)
            else:
                o = _sp(curvature=v)
                assert o.target_v == 4.0, (name, b, "curv", o)
        # a quiet decimal NaN compares unequal to itself without raising; only a signaling
        # NaN raises decimal.InvalidOperation, so both must reach the close-lead cap
        if name == "Decimal":
            import decimal

            o = _sp(ttc_lead=decimal.Decimal("sNaN"))
            assert o.target_v == 8.5, ("Decimal sNaN ttc", o)
        for neg in (-5, -1):
            v = _scalar(ctor, name, neg) if neg == -5 else _scalar(ctor, name, -0.5) if nan_ok else None
            if v is None:
                continue
            for curv in (0.0, 0.05):
                o = _sp(v_cap=v, curvature=curv)
                assert o.target_v == 0.0, (name, neg, "neg cap", o)
        # finite non-negative scalars keep main's answer (also kills S12: fallback True -> cap 0.0)
        for pos, want in ((5, 5.0), (2, 2.0)):
            v = _scalar(ctor, name, pos)
            o = _sp(v_cap=v)
            assert o.target_v == want and type(o.target_v) is float, (name, pos, o)
            o = _sp(ego_speed_mps=v)
            assert o.target_v == 18.0, (name, pos, "ego", o)
        o = _sp(v_cap=_scalar(ctor, name, 0))
        assert o.target_v == 0.0, (name, o)
    # bool keeps main: finite, never negative
    assert _sp(v_cap=True).target_v == 1.0 and _sp(v_cap=False).target_v == 0.0
    assert _sp(ego_speed_mps=True).target_v == 18.0 and _sp(curvature=False).target_v == 18.0
    ok("s_real_scalars_fail_closed", "%s: NaN/+-inf/negative fail closed, finite caps kept"
       % ", ".join(n for n, _ in types_))


def s_decimal_context_traps_off() -> None:
    """Decimal NaN comparisons only raise while the context traps InvalidOperation (default).

    With the trap off they return False, so the NaN checks must not rely on the exception.
    """
    import decimal

    saved = decimal.getcontext().traps[decimal.InvalidOperation]
    decimal.getcontext().traps[decimal.InvalidOperation] = False
    try:
        for v in (decimal.Decimal("NaN"), decimal.Decimal("sNaN")):
            assert _sp(v_cap=v).target_v == 0.0, (v, _sp(v_cap=v))
            assert _sp(ego_speed_mps=v).target_v == 0.0, (v, _sp(ego_speed_mps=v))
            assert _sp(curvature=v).target_v == 4.0, (v, _sp(curvature=v))
            assert _sp(ttc_lead=v).target_v == 8.5, (v, _sp(ttc_lead=v))
        assert _sp(v_cap=decimal.Decimal("-5")).target_v == 0.0
        assert _sp(v_cap=decimal.Decimal("5")).target_v == 5.0
    finally:
        decimal.getcontext().traps[decimal.InvalidOperation] = saved
    assert decimal.getcontext().traps[decimal.InvalidOperation] == saved
    ok("s_decimal_context_traps_off", "Decimal NaN/sNaN fail closed with InvalidOperation trap off")


def s_curve_limit_boundary() -> None:
    """m1/m2: abs(curvature) > 1e-4 is strict, so |k| <= 1e-4 is a straight road even for huge caps."""
    # S21 (> -> >=): at exactly 1e-4 the cap is kept; the mutant would give sqrt(1.5 / 1e-4) = 122.47
    assert _sp(curvature=1e-4, v_cap=200.0).target_v == 200.0, _sp(curvature=1e-4, v_cap=200.0)
    assert _sp(curvature=-1e-4, v_cap=200.0).target_v == 200.0
    # S22 (> 1e-4 -> > 0): 1e-5 keeps the cap; the mutant would give sqrt(1.5 / 1e-5) = 387.30
    assert _sp(curvature=1e-5, v_cap=500.0).target_v == 500.0, _sp(curvature=1e-5, v_cap=500.0)
    assert _sp(curvature=-1e-5, v_cap=500.0).target_v == 500.0
    # just above the threshold the curve limit applies
    o = _sp(curvature=1.0001e-4, v_cap=200.0)
    assert abs(o.target_v - math.sqrt(1.5 / 1.0001e-4)) < 1e-9 and o.target_v < 200.0, o
    ok("s_curve_limit_boundary", "|k| = 1e-4 -> 200.0 at v_cap 200; |k| = 1e-5 -> 500.0 at v_cap 500")


# ------------------------------------------------------------------ corridor regressions
def c1_nonfinite_route_not_drivable() -> None:
    cases = [
        [[{"x": -2.0, "y": 5.0}, {"x": -2.0, "y": -INF}], [{"x": 2.0, "y": 1.0}, {"x": 2.0, "y": 32.0}]],
        [[{"x": -1.3, "y": 5.0}, {"x": -3.5, "y": -INF}], [{"x": 5.1, "y": 1.0}, {"x": -0.6, "y": 32.4}]],
        [[{"x": 0.0, "y": -INF}, {"x": -2.7, "y": 5.0}], [{"x": 3.0, "y": 1.0}, {"x": 2.0, "y": INF}]],
    ]
    for L in cases:
        o = _cor(lanes_bev=L)
        assert not _corridor_issues(o), (L, _corridor_issues(o))
        assert _is_no_route(o), (L, o)
    # roundabout route whose points are NaN while path_conf (0.62) and curvature stay finite:
    # only the path-point check can reject it.
    rb = [
        [{"x": -3.721771261537367, "y": NAN}, {"x": 5.359105838331294, "y": 0.0}, {"x": 1e308, "y": -1e308},
         {"x": -5.107640525908252, "y": 23.814635456825116}, {"x": 5.8629034978844174, "y": 15.7044521499197},
         {"x": 5.0, "y": 22.21160181249901}, {"x": 3.9999673537427807, "y": -3.7826986022171143},
         {"x": -INF, "y": 2.8374650268258996}, {"x": 2.023556144948989, "y": NAN},
         {"x": 2.275881099421447, "y": 14.28446612233526}, {"x": 1.0, "y": 1.9816087995989786}],
        [{"x": -4.696225103963833, "y": INF}, {"x": -4.1971138528629615, "y": 4.637604331067827},
         {"x": 3.0312701575341414, "y": 4.91015417518868}, {"x": 0.0, "y": 24.209006919681613}],
        [{"x": 0.6001869380202587, "y": 15.62962924939773}, {"x": -2.9061690417573702, "y": 5.640097613042039},
         {"x": 1e308, "y": 23.331395413837487}, {"x": 3.273208749947642, "y": 5.0}, {"x": 3.418830660390114, "y": 5.0},
         {"x": 0.2684954329436646, "y": -3.619674462723432}, {"x": 1.6610144832147844, "y": NAN},
         {"x": -0.3807285599354042, "y": -1e308}, {"x": -1.0422331639763422, "y": 27.10722116754168},
         {"x": NAN, "y": 10.46090582785154}, {"x": -5.309990823699477, "y": 16.747721098998475}],
    ]
    from python.planning import path_predictor as _pp
    raw = _pp.predict_path(lanes_bev=rb, lane_conf=0.9, ego_speed_mps=10.0)
    assert raw.prediction == "roundabout" and math.isfinite(raw.path_conf) and math.isfinite(raw.curvature), raw.prediction
    assert any(not math.isfinite(q["x"]) or not math.isfinite(q["y"]) for q in raw.path_ego)
    o = _cor(lanes_bev=rb)
    assert not _corridor_issues(o), _corridor_issues(o)
    assert _is_no_route(o), o
    # a bad route keeps the sanitized width
    o = _cor(lanes_bev=cases[0], path_width=NAN)
    assert _is_no_route(o) and o.path_width == 0.0, o
    ok("c1_nonfinite_route_not_drivable", "inf lane y -> empty path, from_planner False")


def c2_bad_path_width() -> None:
    for pw in (NAN, INF, -INF, -2.0, -1e-300, BIG, -BIG):
        o = _cor(path_width=pw)
        assert _bits(o.path_width) == _bits(0.0), (pw, o.path_width)
        assert o.from_planner is True and len(o.path_ego) == 37, (pw, o.from_planner, len(o.path_ego))
        e = _cor(lanes_bev=[], path_width=pw)
        assert _bits(e.path_width) == _bits(0.0) and _is_no_route(e), (pw, e)
    for pw in (0.0, -0.0, 2.0, 3.5, 0.8):
        assert _bits(_cor(path_width=pw).path_width) == _bits(float(pw)), pw
    assert _cor(path_width=2).path_width == 2.0
    for pw, exc in (("x", ValueError), (None, TypeError)):
        try:
            _cor(path_width=pw)
        except exc:
            continue
        raise AssertionError((pw, "expected", exc.__name__))
    ok("c2_bad_path_width", "NaN/+-inf/negative/+-10**400 width -> 0.0; valid widths bit-identical")


def c3_bigint_inputs_no_crash() -> None:
    for kw in (
        dict(step=BIG), dict(step=-BIG), dict(length_m=BIG), dict(length_m=-BIG),
        dict(lane_conf=BIG), dict(lane_conf=-BIG), dict(ego_speed_mps=BIG), dict(ego_speed_mps=-BIG),
        dict(cipv={"cls": "car", "x": 0.0, "y": BIG}),
        dict(lanes_bev=[[{"x": BIG, "y": 1.0}, {"x": -1.75, "y": 5.0}], _lanes()[1]]),
        dict(lanes_bev=[_lanes()[0], [{"x": 1.75, "y": -BIG}, {"x": 1.75, "y": 5.0}]]),
    ):
        o = _cor(**kw)
        assert not _corridor_issues(o), (list(kw), _corridor_issues(o))
        assert _is_no_route(o), (list(kw), o)
    # curvature is ignored by predict_path (del curvature): bigint curvature stays harmless as on main
    o = _cor(curvature=BIG)
    assert o.from_planner is True and not _corridor_issues(o), o
    ok("c3_bigint_inputs_no_crash", "10**400 inputs -> finite no-route answer")


# ------------------------------------------------------------------ seeded fuzz
def _rand_lanes(rng: random.Random, dirty: bool) -> Any:
    kind = rng.random()
    if kind < 0.08:
        return []
    if kind < 0.12:
        return None
    vals = [NAN, INF, -INF, 0.0, 1.0, -3.0, 1e308, -1e308, 5.0] + ([BIG, -BIG] if dirty else [])
    out = []
    for _ in range(rng.randint(1, 3)):
        pts = []
        for _ in range(rng.randint(0, 12)):
            x = rng.choice(vals) if dirty and rng.random() < 0.3 else rng.uniform(-6, 6)
            y = rng.choice(vals) if dirty and rng.random() < 0.3 else rng.uniform(-5, 40)
            pts.append({"x": x, "y": y})
        out.append(pts)
    return out


def seeded_fuzz() -> None:
    rng = random.Random(SEED)
    egos = [None, 0.0, -0.0, 1.0, 5.0, 10.0, 18.0, -3.0, NAN, INF, -INF, BIG, -BIG]
    curvs = [0.0, 1e-4, 1.0001e-4, 0.01, -0.05, 0.25, 1.0, -1.0, NAN, INF, -INF, BIG]
    ttcs = [None, -1.0, 0.0, 1.2, 3.9, 4.0, 9.0, NAN, INF, -INF, BIG]
    caps = [18.0, 5.0, 0.0, -0.0, 3.0, NAN, INF, -INF, -2.0, BIG]
    aebs = ["off", "warn", "brake", ""]
    n = 0
    for _ in range(20000):
        kw = dict(ego_speed_mps=rng.choice(egos), curvature=rng.choice(curvs), ttc_lead=rng.choice(ttcs),
                  aeb=rng.choice(aebs), v_cap=rng.choice(caps))
        o = plan_speed(**kw)
        n += 1
        if kw["ego_speed_mps"] is None:
            assert o.target_v is None, (kw, o)
        else:
            assert _target_ok(o.target_v), (kw, o)
            cap = kw["v_cap"]
            if isinstance(cap, float) and math.isfinite(cap) and cap >= 0.0:
                assert o.target_v <= cap, (kw, o)
    m = 0
    bad_routes = 0
    for _ in range(3000):
        kw = dict(
            lanes_bev=_rand_lanes(rng, True),
            lane_conf=rng.choice([0.0, 0.9, 1.0, NAN, INF, BIG]),
            curvature=rng.choice([0.0, NAN]),
            cipv=rng.choice([None, {"cls": "car", "x": 0.0, "y": 12.0}, {"cls": "car", "x": 0.0, "y": BIG}]),
            ego_speed_mps=rng.choice([None, 10.0, NAN, BIG]),
            step=rng.choice([1.0, 0.5, NAN, INF, BIG]),
            length_m=rng.choice([36.0, 10.0, NAN, BIG]),
            path_width=rng.choice([2.0, 0.0, -1.0, NAN, INF, BIG]),
        )
        o = build_path_ego(**kw)
        m += 1
        issues = _corridor_issues(o)
        assert not issues, (kw, issues)
        if not o.from_planner:
            bad_routes += 1
    ok("seeded_fuzz", "%d speed + %d corridor cases, %d corridor no-route answers" % (n, m, bad_routes))


# ------------------------------------------------------------------ Hypothesis
def hypothesis_properties() -> None:
    finite = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
    nonfinite = st.sampled_from([NAN, INF, -INF])
    bigint = st.sampled_from([BIG, -BIG])
    wild = st.one_of(st.floats(), finite, nonfinite, bigint, st.integers(min_value=-1000, max_value=1000))
    cfg: dict[str, Any] = dict(deadline=None, derandomize=True, database=None, suppress_health_check=list(HealthCheck))

    @settings(max_examples=300, **cfg)
    @given(ego=wild, curv=wild, ttc=st.one_of(st.none(), wild), aeb=st.sampled_from(["off", "warn", "brake"]),
           cap=wild)
    def speed_bounded(ego: Any, curv: Any, ttc: Any, aeb: str, cap: Any) -> None:
        o = plan_speed(ego_speed_mps=ego, curvature=curv, ttc_lead=ttc, aeb=aeb, v_cap=cap)
        assert _target_ok(o.target_v), (ego, curv, ttc, aeb, cap, o)
        fcap = math.inf if isinstance(cap, int) and abs(cap) > 10 ** 308 else float(cap)
        if math.isfinite(fcap) and fcap >= 0.0:
            assert o.target_v <= fcap, (cap, o)

    @settings(max_examples=200, **cfg)
    @given(ego=st.one_of(st.floats(min_value=-5, max_value=40, allow_nan=False, allow_infinity=False),
                         st.integers(min_value=-5, max_value=40)),
           curv=st.floats(min_value=-2, max_value=2, allow_nan=False, allow_infinity=False),
           ttc=st.one_of(st.none(), st.floats(allow_nan=False)),
           aeb=st.sampled_from(["off", "warn", "brake"]),
           cap=st.floats(min_value=0.0, max_value=40.0, allow_nan=False, allow_infinity=False))
    def speed_matches_reference(ego: Any, curv: float, ttc: Any, aeb: str, cap: float) -> None:
        # Independent restatement of origin/main plan_speed on finite inputs.
        v_curve = cap
        if abs(curv) > 1e-4:
            v_curve = min(cap, max(4.0, math.sqrt(max(0.0, 1.5 / abs(curv)))))
        ref = min(cap, v_curve)
        if aeb == "brake":
            ref = 0.0
        elif aeb == "warn" and ttc is not None:
            ref = min(ref, max(2.0, ego * 0.6))
        elif ttc is not None and ttc < 4.0:
            ref = min(ref, max(3.0, ego * 0.85))
        o = plan_speed(ego_speed_mps=ego, curvature=curv, ttc_lead=ttc, aeb=aeb, v_cap=cap)
        assert _bits(o.target_v) == _bits(float(ref)), (ego, curv, ttc, aeb, cap, o, ref)

    coord = st.one_of(
        st.floats(min_value=-8.0, max_value=40.0, allow_nan=False, allow_infinity=False),
        st.sampled_from([NAN, INF, -INF, 1e308, -1e308]),
    )
    poly = st.lists(st.tuples(coord, coord), min_size=0, max_size=10).map(lambda ps: [{"x": x, "y": y} for x, y in ps])

    @settings(max_examples=250, **cfg)
    @given(lanes=st.one_of(st.none(), st.lists(poly, min_size=0, max_size=3)),
           lc=st.sampled_from([0.0, 0.9, NAN, INF]), ego=st.sampled_from([None, 0.0, 10.0, NAN]),
           pw=st.one_of(st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
                        nonfinite, st.floats(min_value=-10.0, max_value=-0.01), bigint),
           step=st.sampled_from([1.0, 0.5, NAN, INF]), length=st.sampled_from([36.0, 12.0, NAN, INF]))
    def corridor_finite(lanes: Any, lc: float, ego: Any, pw: Any, step: float, length: float) -> None:
        o = build_path_ego(lanes_bev=lanes, lane_conf=lc, curvature=0.0, cipv=None, ego_speed_mps=ego,
                           step=step, length_m=length, path_width=pw)
        assert not _corridor_issues(o), _corridor_issues(o)
        fpw = 0.0 if isinstance(pw, int) else float(pw)
        if not (math.isfinite(fpw) and fpw >= 0.0):
            assert _bits(o.path_width) == _bits(0.0), (pw, o.path_width)
        else:
            assert _bits(o.path_width) == _bits(fpw), (pw, o.path_width)

    speed_bounded()
    speed_matches_reference()
    corridor_finite()
    ok("hypothesis_properties", "300+200+250 examples, derandomize=True")


def budgets_and_imports(started: float) -> None:
    rss = _peak_rss_gb()
    elapsed = time.time() - started
    assert rss < RSS_BUDGET_GB, rss
    assert elapsed < TIME_BUDGET_S, elapsed
    assert "beamngpy" not in sys.modules, "beamngpy imported"
    ok("budgets_and_imports", "peak RSS %.3f GB, %.2fs, beamngpy not imported" % (rss, elapsed))


TESTS = [
    s4_nonfinite_ego_speed,
    s5_nonfinite_curvature,
    s6_nan_ttc,
    s7_bad_v_cap,
    speed_type_errors_unchanged,
    s_real_scalars_fail_closed,
    s_decimal_context_traps_off,
    s_curve_limit_boundary,
    c1_nonfinite_route_not_drivable,
    c2_bad_path_width,
    c3_bigint_inputs_no_crash,
    seeded_fuzz,
]


def main() -> None:
    started = time.time()
    for fn in TESTS:
        fn()
    _hyp(hypothesis_properties)
    budgets_and_imports(started)
    print("test_planning_safety_fuzz: %d/%d OK (%.2fs)" % (len(PASSED), len(PASSED), time.time() - started))


def test_planning_safety_fuzz() -> None:
    main()


if __name__ == "__main__":
    main()
