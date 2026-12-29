#!/usr/bin/env python3
"""Adversarial fuzz + property tests for four training-label modules (Breaker, swarm-4).

BREAKER method: invariants first, then attack them (Hypothesis when installed, always a
seeded deterministic fuzz plus extreme-value boundary probes), then pin every fixed bug.

Targets:
* python/train/vehicle_labels.py       - traffic rows -> ego-frame object labels
* python/train/stop_events.py          - offline stop-sign / light event scoring
* python/train/intersection_labels.py  - signs / stop-line sidecar joins
* python/train/ctl_targets.py          - control-head targets, masks, verdicts

Fixed bugs pinned here (regressions named bNN_*):
  B1  vehicle: pos / brake_lights int 10**400 raised OverflowError
  B2  vehicle: yaw lost (box dropped / heading wrong) when |ego pos| >= ~1e16
  B3  vehicle: vel (1e308, 1e308) overflowed hypot -> RuntimeWarning, inf speed
  B4  vehicle: ego -1e308 vs car +1e308 stored inf/nan in the float32 object row
  B5  intersection: _tkey(10**400) and y_m 10**400 raised OverflowError
  B6  intersection: bars that are not a list (5) raised TypeError
  B7  intersection: y_m = +-1e308 stored +-inf with mask 1 (RuntimeWarning)
  B8  intersection: joined stop_line of wrong type raised; NaN value kept mask 1
  B9  intersection: torn sidecar JSON line raised JSONDecodeError; non-dict row raised
  B10 stop_events: malformed stops (int, None item, missing id, bad y) raised
  B11 stop_events: ctl_brake 'x' / 10**400 raised
  B12 stop_events: NaN target x leaked NaN first_bearing_deg into the result
  B13 stop_events: non-mapping row raised AttributeError, not StopEventError
  B14 ctl: _num / lag_stats with int 10**400 raised OverflowError
  B15 ctl: row id i=inf raised OverflowError
  B16 ctl: lag t=1e308, cam -1e308 -> inf lag (RuntimeWarning)
  B17 ctl: cond speed/yaw 1e308 stored inf (RuntimeWarning)
  B18 ctl: lane_verdict(nan, 1.0) -> FAIL instead of UNPROVEN
  R2 m1 stop_events: +/-inf target x/y gave a finite bearing (90/0/135/180 deg)
  R2 m2 stop_events: _check t / v / speed_key int 10**400 raised OverflowError
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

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

        DWORD = ctypes.c_uint32
        SIZE_T = ctypes.c_size_t

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", DWORD),
                ("PageFaultCount", DWORD),
                ("PeakWorkingSetSize", SIZE_T),
                ("WorkingSetSize", SIZE_T),
                ("QuotaPeakPagedPoolUsage", SIZE_T),
                ("QuotaPagedPoolUsage", SIZE_T),
                ("QuotaPeakNonPagedPoolUsage", SIZE_T),
                ("QuotaNonPagedPoolUsage", SIZE_T),
                ("PagefileUsage", SIZE_T),
                ("PeakPagefileUsage", SIZE_T),
            ]

        assert ctypes.sizeof(_PMC) == 72, ctypes.sizeof(_PMC)
        assert _PMC.PeakWorkingSetSize.offset == 8
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
    import psutil  # type: ignore[import-not-found]

    return float(psutil.Process().memory_info().rss) / float(1024 ** 3)


ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except ImportError:  # seeded deterministic fuzz below still runs every property
    _HAS_HYPOTHESIS = False

from python.train import ctl_targets as CT  # noqa: E402
from python.train import intersection_labels as IL  # noqa: E402
from python.train import stop_events as SE  # noqa: E402
from python.train import vehicle_labels as VL  # noqa: E402
from python.train.scene_net import N_OBJECTS, OBJECT_FEAT  # noqa: E402

CLIP015 = Path("/workspace/rv-preview/v2src/clip015/state.jsonl")
CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/state.jsonl")
RSS_BUDGET_GB = 12.0
NAN, INF = float("nan"), float("inf")
BIG = 10 ** 400
SEED = 20261222
F32_MAX = float(np.finfo(np.float32).max)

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


def _raises(exc: type[BaseException], fn: Any) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ============================================================================
# vehicle_labels
# ============================================================================

def _car(**kw: Any) -> dict[str, Any]:
    base = {"pos": [0.0, 10.0], "dir": [0.0, 1.0], "vel": [0.0, 1.0], "name": "gvd_traffic_0"}
    base.update(kw)
    return base


EGO = {"pos": [0.0, 0.0], "dir": [0.0, 1.0]}


def _check_vehicle(out: dict[str, np.ndarray]) -> None:
    if out == {}:
        return
    assert out["objects"].shape == (N_OBJECTS, OBJECT_FEAT) and out["objects"].dtype == np.float32
    assert out["object_class"].shape == (N_OBJECTS,) and out["object_valid"].shape == (N_OBJECTS,)
    valid = out["object_valid"] > 0.5
    objs = out["objects"]
    assert np.all(np.isfinite(objs[valid])), objs[valid]
    yaw = objs[valid, 2].astype(np.float64)
    assert np.all(yaw > -math.pi - 1e-6) and np.all(yaw <= math.pi + 1e-6), yaw
    assert np.all(objs[valid, 5] >= 0.0)
    assert np.all(objs[~valid] == 0.0)
    lamps, seen = out["brake_lights"], out["brake_lights_valid"]
    assert np.all(np.isin(seen, (0.0, 1.0)))
    lit = seen > 0.5
    assert np.all(np.isin(lamps[lit], (0.0, 1.0)))
    assert np.all(seen[~valid] == 0.0)


def b01_vehicle_bigint_fields_do_not_raise() -> None:
    out = VL.traffic_object_labels({**EGO, "traffic": [_car(pos=[BIG, 0]), _car()]})
    assert int(out["object_valid"].sum()) == 1
    out = VL.traffic_object_labels({**EGO, "traffic": [_car(brake_lights=BIG)]}, brake_light_head=True)
    assert int(out["object_valid"].sum()) == 1
    assert float(out["brake_lights_valid"][0]) == 0.0 and math.isnan(float(out["brake_lights"][0]))
    assert VL._pair([BIG, 1]) is None and VL._pair({"x": -BIG, "y": 0}) is None
    ok("b01_vehicle_bigint_fields_do_not_raise")


def b02_vehicle_yaw_survives_large_ego_coords() -> None:
    for ex in (0.0, 1e10, 1e16, 1e18, -1e17):
        row = {"pos": [ex, 0.0], "dir": [0.0, 1.0], "traffic": [_car(pos=[ex, 10.0], dir=[1.0, 0.0])]}
        out = VL.traffic_object_labels(row)
        assert int(out["object_valid"].sum()) == 1, (ex, out["object_valid"])
        assert abs(float(out["objects"][0, 2])) < 1e-6, (ex, out["objects"][0])
        row["traffic"] = [_car(pos=[ex, 10.0], dir=[0.0, -1.0])]
        out = VL.traffic_object_labels(row)
        assert abs(float(out["objects"][0, 2]) + math.pi / 2.0) < 1e-5, (ex, out["objects"][0])
    # Huge finite direction components keep their angle: atan2(1e308, 1e308) = pi/4 -> pi/2 - pi/4.
    yaw = VL._yaw([1e308, 1e308], [0.0, 0.0], [0.0, 1.0])
    assert yaw is not None and abs(yaw - math.pi / 4.0) < 1e-9, yaw
    assert VL._yaw([0.0, 0.0], [0.0, 0.0], [0.0, 1.0]) is None
    assert VL._yaw([1e-12, 0.0], [0.0, 0.0], [0.0, 1.0]) is None
    ok("b02_vehicle_yaw_survives_large_ego_coords")


def b03_vehicle_huge_speed_is_dropped_not_inf() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = VL.traffic_object_labels({**EGO, "traffic": [_car(vel=[1e308, 1e308])]})
        assert int(out["object_valid"].sum()) == 0
        out = VL.traffic_object_labels({**EGO, "traffic": [_car(vel=[1e200, -1e200]), _car(vel=[3.0, 4.0])]})
    assert int(out["object_valid"].sum()) == 1 and abs(float(out["objects"][0, 5]) - 5.0) < 1e-5
    assert VL._speed([0.0, 0.0]) == 0.0
    assert VL._speed([1e30, 0.0]) == 1e30
    ok("b03_vehicle_huge_speed_is_dropped_not_inf")


def b04_vehicle_extreme_positions_never_store_inf_or_nan() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": [0.0, 1.0], "traffic": [_car(pos=[1e308, 0.0])]})
        assert int(out["object_valid"].sum()) == 0
        out = VL.traffic_object_labels({"pos": [0.0, -1e308], "dir": [1.0, 0.0],
                                        "traffic": [_car(pos=[1e30, 1e308]), _car()]})
    _check_vehicle(out)
    ok("b04_vehicle_extreme_positions_never_store_inf_or_nan")


def vehicle_contract_basics() -> None:
    assert VL.traffic_object_labels(None) == {}
    assert VL.traffic_object_labels({**EGO}) == {}
    for bad in (None, 5, "abc", {"a": 1}):
        out = VL.traffic_object_labels({**EGO, "traffic": bad})
        assert int(out["object_valid"].sum()) == 0
        _check_vehicle(out)
    out = VL.traffic_object_labels({**EGO, "tags": {"traffic": [_car()]}})
    assert int(out["object_valid"].sum()) == 1
    # Frame: x right, y forward. Ego heading +x (world), car at world +x is ahead.
    out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": [1.0, 0.0],
                                    "traffic": [_car(pos=[10.0, -3.0], dir=[1.0, 0.0])]})
    assert abs(float(out["objects"][0, 0]) - 3.0) < 1e-5 and abs(float(out["objects"][0, 1]) - 10.0) < 1e-5
    assert abs(float(out["objects"][0, 2]) - math.pi / 2.0) < 1e-5
    # Brake lights: exact 0/1 only, null masked, flag gates the mask.
    for lamp, want, seen in ((1, 1.0, 1.0), (0, 0.0, 1.0), (None, None, 0.0), (0.5, None, 0.0), ("x", None, 0.0)):
        out = VL.traffic_object_labels({**EGO, "traffic": [_car(brake_lights=lamp)]}, brake_light_head=True)
        assert float(out["brake_lights_valid"][0]) == seen, lamp
        if want is None:
            assert math.isnan(float(out["brake_lights"][0])), lamp
        else:
            assert float(out["brake_lights"][0]) == want
    out = VL.traffic_object_labels({**EGO, "traffic": [_car(brake_lights=1)]})
    assert float(out["brake_lights_valid"][0]) == 0.0
    # More cars than slots: capped at N_OBJECTS.
    out = VL.traffic_object_labels({**EGO, "traffic": [_car(pos=[float(i), 5.0]) for i in range(N_OBJECTS + 5)]})
    assert int(out["object_valid"].sum()) == N_OBJECTS
    ok("vehicle_contract_basics")


_JUNK = [None, True, False, "a", "", 0, 1, -1, 0.5, NAN, INF, -INF, 1e308, -1e308, BIG, -BIG, [], [1], [1, 2],
         [1, 2, 3], ["a", 1], [True, 1], {"x": 1}, {"x": 1, "y": 2}, (0.0, 1.0)]


def _junk(rng: random.Random) -> Any:
    v = rng.choice(_JUNK)
    if isinstance(v, list):
        return list(v)
    if isinstance(v, dict):
        return dict(v)
    return v


def vehicle_seeded_fuzz(n: int = 700) -> None:
    rng = random.Random(SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(n):
            traffic: Any = []
            for _j in range(rng.randint(0, 6)):
                item: Any = {}
                for key in ("pos", "dir", "vel"):
                    item[key] = _junk(rng) if rng.random() < 0.4 else [rng.uniform(-1e6, 1e6), rng.uniform(-1e6, 1e6)]
                if rng.random() < 0.5:
                    item["brake_lights"] = _junk(rng)
                if rng.random() < 0.1:
                    item = _junk(rng)
                traffic.append(item)
            if rng.random() < 0.1:
                traffic = _junk(rng)
            row: Any = {"traffic": traffic}
            if rng.random() < 0.5:
                row["ego"] = {"pos": _junk(rng) if rng.random() < 0.3 else [rng.uniform(-1e18, 1e18), 0.0],
                              "dir": _junk(rng) if rng.random() < 0.3 else [rng.uniform(-1, 1), rng.uniform(-1, 1)]}
            else:
                row["pos"] = [rng.uniform(-1e6, 1e6), rng.uniform(-1e6, 1e6)]
                row["dir"] = [0.0, 1.0]
            if rng.random() < 0.05:
                row = _junk(rng)
                if not isinstance(row, dict):
                    row = None
            out = VL.traffic_object_labels(row, brake_light_head=rng.choice([None, True, False]))
            _check_vehicle(out)
    ok("vehicle_seeded_fuzz", str(n) + " rows")


def vehicle_hypothesis() -> None:
    finite = st.floats(allow_nan=True, allow_infinity=True, width=64)
    coord = st.one_of(finite, st.integers(-BIG, BIG), st.none(), st.text(max_size=3), st.booleans())
    pair = st.one_of(st.lists(coord, max_size=3), st.none(), st.dictionaries(st.sampled_from(["x", "y"]), coord))

    @settings(max_examples=150, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(ex=finite, ey=finite, hx=finite, hy=finite, cars=st.lists(st.tuples(pair, pair, pair), max_size=5))
    def prop(ex: float, ey: float, hx: float, hy: float, cars: list[Any]) -> None:
        row = {"ego": {"pos": [ex, ey], "dir": [hx, hy]},
               "traffic": [{"pos": p, "dir": d, "vel": v} for p, d, v in cars]}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = VL.traffic_object_labels(row, brake_light_head=True)
        _check_vehicle(out)

    prop()
    ok("vehicle_hypothesis", "150 examples")


def vehicle_yaw_matches_rotation_property() -> None:
    rng = random.Random(SEED + 1)
    for _ in range(400):
        eh = rng.uniform(-math.pi, math.pi)
        th = rng.uniform(-math.pi, math.pi)
        ex, ey = rng.uniform(-1e5, 1e5), rng.uniform(-1e5, 1e5)
        yaw = VL._yaw([math.cos(th), math.sin(th)], [ex, ey], [math.cos(eh), math.sin(eh)])
        # World heading angle measured CCW from +x; ego frame yaw = pi/2 + (th - eh), wrapped to (-pi, pi].
        want = math.pi / 2.0 + (th - eh)
        want = math.atan2(math.sin(want), math.cos(want))
        if want <= -math.pi + 1e-12:
            want = math.pi
        assert yaw is not None
        d = math.atan2(math.sin(yaw - want), math.cos(yaw - want))
        assert abs(d) < 1e-9, (eh, th, yaw, want)
    ok("vehicle_yaw_matches_rotation_property", "400 headings")


# ============================================================================
# intersection_labels
# ============================================================================

def _bar(y: Any, src: str = "stop_line", valid: Any = True) -> dict[str, Any]:
    return {"src": src, "y_m": y, "valid": valid}


def b05_intersection_bigint_stamps_and_distances() -> None:
    assert IL._tkey(BIG) == str(BIG)
    assert IL._tkey(1.23456) == "1.2346"
    assert IL._tkey("abc") == "abc"
    v, m = IL.stop_line_target([_bar(BIG), _bar(12.0)])
    assert float(v[0]) == 12.0 and float(m[0]) == 1.0
    v, m = IL.stop_line_target([_bar(-BIG)])
    assert float(m.sum()) == 0.0
    ok("b05_intersection_bigint_stamps_and_distances")


def b06_intersection_non_list_bars_masked() -> None:
    for bars in (5, "ab", {"src": "stop_line"}, 1.5, True):
        v, m = IL.stop_line_target(bars)
        assert float(m.sum()) == 0.0 and v.shape == (2,)
    v, m = IL.stop_line_target((_bar(7.0),))
    assert float(v[0]) == 7.0
    ok("b06_intersection_non_list_bars_masked")


def b07_intersection_float32_overflow_distance_masked() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for y in (1e308, -1e308, 1e39, -3.5e38):
            v, m = IL.stop_line_target([_bar(y)])
            assert float(m.sum()) == 0.0 and np.all(np.isfinite(v)), y
        v, m = IL.stop_line_target([_bar(1e308), _bar(3e38)])
    assert float(v[0]) == np.float32(3e38) and float(m[0]) == 1.0
    v, m = IL.stop_line_target([_bar(F32_MAX)])
    assert np.isfinite(v[0]) and float(m[0]) == 1.0
    ok("b07_intersection_float32_overflow_distance_masked")


def b08_intersection_joined_arrays_sanitised() -> None:
    for sv, sm in (("ab", [1, 1]), ({"a": 1}, [1, 1]), ([1, 2], "zz"), ([[1, 2]], [1, 1]), ([BIG, 1], [1, 1])):
        v, m = IL.stop_line_arrays({"stop_line": sv, "stop_line_valid": sm})
        assert v.shape == (2,) and m.shape == (2,)
        if not (isinstance(sv, list) and sv == [[1, 2]]):
            assert float(m.sum()) == 0.0, (sv, sm, m)
    for sv, sm in (([NAN, 1.0], [1.0, 1.0]), ([INF, 1.0], [1.0, 1.0]), ([5.0, 1.0], [NAN, 1.0]),
                   ([None, 1.0], [1.0, 1.0]), ([5.0, NAN], [1.0, 1.0])):
        v, m = IL.stop_line_arrays({"stop_line": sv, "stop_line_valid": sm})
        assert np.all(np.isfinite(v)) and np.all(np.isfinite(m)), (sv, sm, v, m)
    v, m = IL.stop_line_arrays({"stop_line": [NAN, 1.0], "stop_line_valid": [1.0, 1.0]})
    assert float(m[0]) == 0.0 and float(v[0]) == 0.0 and float(m[1]) == 1.0 and float(v[1]) == 1.0
    v, m = IL.stop_line_arrays({"stop_line": [5.0, 1.0], "stop_line_valid": [1.0, 1.0]})
    assert float(v[0]) == 5.0 and float(m.sum()) == 2.0
    v, m = IL.stop_line_arrays({"stop_line": [5.0], "stop_line_valid": [1.0]})
    assert float(v[0]) == 5.0 and float(m[0]) == 1.0 and float(m[1]) == 0.0
    ok("b08_intersection_joined_arrays_sanitised")


def b09_intersection_torn_sidecar_and_bad_rows() -> None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "signs.jsonl").write_text('{"t": 1.0, "signs": [{"cls": "stop_sign"}]}\nnot json\n[1, 2]\n'
                                         '{"t": 3.0, "err": "x"}\n', encoding="utf-8")
        Path(d, "stoplines.jsonl").write_text('{"t": 1.0, "bars": [{"src": "stop_line", "y_m": 9.0, "valid": true}]}\n'
                                              '{"t": 2.0, "bars"\n', encoding="utf-8")
        rows: list[Any] = [{"t": 1.0}, {"t": 2.0}, {"t": 3.0}, 5, None, {"t": BIG}]
        counts = IL.attach_sign_labels(rows, default_root=d)
        assert counts["parsed"] == 1 and counts["masked"] == 3 and counts["absent"] == 2, counts
        assert rows[0]["signs"] == [{"cls": "stop_sign"}]
        assert "signs" not in rows[1] and "signs" not in rows[2]
        rows = [{"t": 1.0}, {"t": 2.0}, 5, None]
        counts = IL.attach_stop_lines(rows, default_root=d)
        assert counts["valid"] == 1 and counts["masked"] == 1, counts
        assert float(rows[0]["stop_line"][0]) == 9.0 and float(rows[1]["stop_line_valid"].sum()) == 0.0
    ok("b09_intersection_torn_sidecar_and_bad_rows")


def intersection_seeded_fuzz(n: int = 500) -> None:
    rng = random.Random(SEED + 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(n):
            bars: Any = []
            good: list[float] = []
            for _j in range(rng.randint(0, 5)):
                y = rng.choice([rng.uniform(-5, 90), _junk(rng)])
                bar = _bar(y, rng.choice(["stop_line", "mask", ""]), rng.choice([True, False, 1, None]))
                if rng.random() < 0.1:
                    bar = _junk(rng)
                bars.append(bar)
                if isinstance(bar, dict) and bar.get("src") == "stop_line" and bar.get("valid") is True:
                    try:
                        fy = float(y)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if math.isfinite(fy) and abs(fy) <= F32_MAX:
                        good.append(fy)
            if rng.random() < 0.1:
                bars = _junk(rng)
            v, m = IL.stop_line_target(bars)
            assert np.all(np.isfinite(v)) and np.all(np.isfinite(m))
            if isinstance(bars, (list, tuple)) and good:
                assert float(m[0]) == 1.0 and abs(float(v[0]) - min(good)) <= 1e-4 * max(1.0, abs(min(good)))
            else:
                assert float(m.sum()) == 0.0
            row = {"stop_line": _junk(rng), "stop_line_valid": _junk(rng)}
            v, m = IL.stop_line_arrays(row)
            assert v.shape == (2,) and np.all(np.isfinite(v)) and np.all(np.isfinite(m))
    ok("intersection_seeded_fuzz", str(n) + " bar lists")


def intersection_hypothesis() -> None:
    ys = st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.integers(-BIG, BIG), st.none(), st.text(max_size=2))
    bar = st.one_of(st.fixed_dictionaries({"src": st.sampled_from(["stop_line", "mask"]),
                                           "y_m": ys, "valid": st.sampled_from([True, False, 1])}),
                    st.none(), st.integers())

    @settings(max_examples=150, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(bars=st.one_of(st.lists(bar, max_size=6), st.integers(), st.none()))
    def prop(bars: Any) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            v, m = IL.stop_line_target(bars)
        assert v.dtype == np.float32 and np.all(np.isfinite(v)) and np.all(np.isfinite(m))
        assert float(m[0]) == float(m[1])

    prop()
    ok("intersection_hypothesis", "150 examples")


# ============================================================================
# stop_events
# ============================================================================

def _approach(n: int = 70, cls: str = "stop_sign", x: float = 1.0, stop_at: float | None = 5.0) -> list[dict[str, Any]]:
    """Ego drives 5 m/s at a stop target; optionally stops at t=stop_at for good."""
    rows = []
    y = 35.0
    t = 0.0
    for i in range(n):
        stopped = stop_at is not None and t >= stop_at
        rows.append({"t": round(t, 3), "v": 0.0 if stopped else 5.0, "split": "holdout", "source": "s",
                     "ctl_brake": 0.8 if (stop_at is not None and t >= stop_at - 1.0) else 0.0,
                     "stops": [{"id": "a", "cls": cls, "x": x, "y": y}]})
        if not stopped:
            y -= 0.5
        t += 0.1
    return rows


def _summary(res: dict[str, Any]) -> tuple[Any, ...]:
    return (res["events"], res["missed"], res["false_brakes"], res["green_false_brakes"])


def _no_nan(value: Any) -> None:
    if isinstance(value, dict):
        for v in value.values():
            _no_nan(v)
    elif isinstance(value, list):
        for v in value:
            _no_nan(v)
    elif isinstance(value, float):
        assert math.isfinite(value), value


def stop_events_contract_basics() -> None:
    held = SE.score(_approach())
    assert held["events"] == 1 and held["missed"] == 0, held["detail"]
    assert held["detail"][0]["held"] is True
    miss = SE.score(_approach(stop_at=None))
    assert miss["events"] == 1 and miss["missed"] == 1
    assert SE.score([])["events"] == 0 and SE.score([])["km"] == 0.0
    assert SE.score(_approach(n=1))["events"] in (0, 1)
    for bad in (None, "fast", NAN, INF, -1.0):
        rows = _approach()
        rows[3]["v"] = bad
        assert _raises(SE.StopEventError, lambda: SE.score(rows)), bad
    json.dumps(held, allow_nan=False)
    ok("stop_events_contract_basics")


def b10_stop_events_malformed_stops_do_not_raise() -> None:
    base = SE.score(_approach())
    for junk in (5, "ab", {"id": "a"}, None):
        rows = _approach()
        rows[10]["stops"] = junk
        res = SE.score(rows)
        assert res["events"] == 1, (junk, res["events"])
    for item in (None, "x", 3, {"cls": "stop_sign", "x": 0, "y": 1}, ["id"]):
        rows = _approach()
        rows[10]["stops"] = [item, *rows[10]["stops"]]
        assert SE.score(rows)["events"] == 1, item
    # A target with no finite y is a dropped label: the approach is unchanged.
    for y in (None, "a", NAN, BIG):
        rows = _approach()
        rows[20]["stops"][0]["y"] = y
        res = SE.score(rows)
        assert _summary(res) == _summary(base), (y, _summary(res))
    rows = _approach()
    for r in rows:
        r["stops"][0]["y"] = "bad"
    assert SE.score(rows)["events"] == 0
    ok("b10_stop_events_malformed_stops_do_not_raise")


def b11_stop_events_bad_brake_is_not_an_onset() -> None:
    rows = []
    for i in range(30):
        rows.append({"t": i * 0.1, "v": 10.0, "split": "holdout", "source": "s", "ctl_brake": 0.0, "stops": []})
    rows[10]["ctl_brake"] = 0.9
    base = SE.score(rows)
    assert base["false_brakes"] == 1
    for bad in ("x", BIG, [1], {"a": 1}):
        rr = [dict(r) for r in rows]
        rr[20]["ctl_brake"] = bad
        assert SE.score(rr)["false_brakes"] == 1, bad
    rr = [dict(r) for r in rows]
    rr[10]["ctl_brake"] = "0.9"
    assert SE.score(rr)["false_brakes"] == 1
    ok("b11_stop_events_bad_brake_is_not_an_onset")


def b12_stop_events_nan_bearing_is_none() -> None:
    for x in (NAN, "a", None, BIG):
        rows = _approach(x=1.0)
        for r in rows:
            r["stops"][0]["x"] = x
        res = SE.score(rows)
        assert res["events"] == 1
        assert res["detail"][0]["first_bearing_deg"] is None, (x, res["detail"])
        assert "stop_side_angle" not in res["detail"][0]["slices"]
        json.dumps(res, allow_nan=False)
    assert math.isnan(SE.bearing_deg({"y": 1.0}))
    assert abs(SE.bearing_deg({"x": 1.0, "y": 1.0}) - 45.0) < 1e-9
    ok("b12_stop_events_nan_bearing_is_none")


def b13_stop_events_non_mapping_row_is_stop_event_error() -> None:
    for bad in (5, "abc", None, [1]):
        assert _raises(SE.StopEventError, lambda: SE.score([bad])), bad
    ok("b13_stop_events_non_mapping_row_is_stop_event_error")


def r2_m1_stop_events_inf_bearing_is_none() -> None:
    """R2 m1: +/-inf x or y is non-finite -> bearing_deg NaN -> first_bearing_deg None."""
    for tgt in ({"x": INF, "y": 5}, {"x": 1, "y": INF}, {"x": -INF, "y": -INF},
                {"x": -INF, "y": 5}, {"x": 1, "y": -INF}, {"x": INF, "y": INF}):
        assert math.isnan(SE.bearing_deg(tgt)), (tgt, SE.bearing_deg(tgt))
    # Finite inputs are unchanged.
    assert abs(SE.bearing_deg({"x": 1.0, "y": 1.0}) - 45.0) < 1e-9
    assert abs(SE.bearing_deg({"x": -3.0, "y": 0.0}) - 90.0) < 1e-9
    # End-to-end: inf x on every row.
    for x in (INF, -INF):
        rows = _approach(x=1.0)
        for r in rows:
            r["stops"][0]["x"] = x
        res = SE.score(rows)
        assert res["events"] == 1
        assert res["detail"][0]["first_bearing_deg"] is None, (x, res["detail"])
        json.dumps(res, allow_nan=False)
    # End-to-end: inf y only at first sighting (later rows finite, so the event exists).
    for y in (INF, -INF):
        rows = _approach(x=1.0)
        rows[0]["stops"][0]["y"] = y
        res = SE.score(rows)
        assert res["events"] == 1
        assert res["detail"][0]["first_bearing_deg"] is None, (y, res["detail"])
        json.dumps(res, allow_nan=False)
    ok("r2_m1_stop_events_inf_bearing_is_none")


def r2_m2_stop_events_bigint_t_v_is_stop_event_error() -> None:
    """R2 m2: bigint t / v / speed_key overflow float() -> StopEventError, not OverflowError."""
    for key in ("t", "v"):
        for big in (BIG, -BIG):
            rows = _approach()
            rows[5][key] = big
            assert _raises(SE.StopEventError, lambda: SE.score(rows)), (key, big)
    for big in (BIG, -BIG):
        rows = _approach()
        for r in rows:
            r["pred_v"] = r["v"]
        rows[5]["pred_v"] = big
        assert _raises(SE.StopEventError, lambda: SE.score(rows, speed_key="pred_v")), ("pred_v", big)
        assert _raises(SE.StopEventError, lambda: SE._check(rows[5], "pred_v")), ("_check pred_v", big)
    # The other two caught exception types stay pinned on the same lines (TypeError, ValueError).
    for key in ("t", "v", "pred_v"):
        for bad in ([1], {"a": 1}, "x"):
            rows = _approach()
            for r in rows:
                r["pred_v"] = r["v"]
            rows[5][key] = bad
            assert _raises(SE.StopEventError, lambda: SE.score(rows, speed_key="pred_v")), (key, bad)

    class _Boom:
        def __float__(self) -> float:
            raise RuntimeError("not a conversion error")

    # Only conversion errors are mapped; any other exception from float() must propagate unchanged.
    for key in ("t", "v", "pred_v"):
        rows = _approach()
        for r in rows:
            r["pred_v"] = r["v"]
        rows[5][key] = _Boom()
        try:
            SE.score(rows, speed_key="pred_v")
        except RuntimeError:
            pass
        else:
            raise AssertionError(key + ": non-conversion error was swallowed")
    # A valid pred_v profile still scores.
    rows = _approach()
    for r in rows:
        r["pred_v"] = r["v"]
    assert SE.score(rows, speed_key="pred_v")["events"] == 1
    ok("r2_m2_stop_events_bigint_t_v_is_stop_event_error")


def r3_stop_events_survivor_pins() -> None:
    """R3: pin the 7 stop_events mutants that survived Skeptic R2 (SE-129/150/210a/217a/217b/269a/234a)."""
    # SE-129: tuple stops are accepted exactly like list stops.
    rows = _approach()
    base = SE.score(rows)
    tup = [dict(r, stops=tuple(dict(s) for s in r["stops"])) for r in rows]
    res = SE.score(tup)
    assert res["events"] == base["events"] == 1 and res["detail"] == base["detail"], (res["detail"], base["detail"])

    # SE-150: a stop target with no "y" is not in the window (no KeyError); the false brake counts.
    fb = [{"t": i * 0.1, "v": 10.0, "split": "holdout", "source": "s", "ctl_brake": 0.9 if i == 10 else 0.0,
           "stops": []} for i in range(30)]
    fb[10]["stops"] = [{"id": "z", "cls": "stop_sign", "x": 0.0}]
    assert SE.score(fb)["false_brakes"] == 1
    assert SE._in_window({"id": "z", "cls": "stop_sign"}) is False

    # SE-210a / SE-217a: id-less mapping targets are ignored wherever they sit (no KeyError).
    for pos in ("before", "after"):
        rr = _approach()
        for r in rr:
            junk = {"cls": "stop_sign", "x": 0.0, "y": 5.0}
            r["stops"] = [junk, *r["stops"]] if pos == "before" else [*r["stops"], junk]
        res = SE.score(rr)
        assert res["events"] == 1 and res["detail"][0]["id"] == "a", (pos, res["detail"])

    # SE-217b: junk non-mapping entries before the match in the entry row (no TypeError).
    rr = _approach()
    rr[0]["stops"] = [None, "x", 3, *rr[0]["stops"]]
    res = SE.score(rr)
    assert res["events"] == 1 and res["detail"] == base["detail"], res["detail"]

    # SE-269a: red->green path (flag False) with an id-less mapping target in the window rows.
    rg = _approach(cls="traffic_light", stop_at=None)
    for r in rg:
        r["stops"][0]["state"] = "green" if r["stops"][0]["y"] <= 15.0 else "red"
        r["stops"] = [{"cls": "traffic_light", "state": "green", "x": 0.0, "y": 5.0}, *r["stops"]]
    saved = SE.RED_TO_GREEN_PROCEED_IS_MISS
    try:
        SE.RED_TO_GREEN_PROCEED_IS_MISS = False
        assert SE.score(rg)["events"] == 0
        SE.RED_TO_GREEN_PROCEED_IS_MISS = True
        on = SE.score(rg)
        assert on["events"] == 1 and on["missed"] == 1, on["detail"]
    finally:
        SE.RED_TO_GREEN_PROCEED_IS_MISS = saved
    assert SE.RED_TO_GREEN_PROCEED_IS_MISS is True

    # SE-234a: y == -LINE_TOL_M is still inside the window (strict <), so a hold there counts.
    def hold_at(y_hold: float) -> dict[str, Any]:
        ys = [6.0, 4.0, 2.0, 0.5, y_hold, y_hold, y_hold, -1.5, -2.0]
        vs = [5.0, 5.0, 5.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return SE.score([{"t": round(i * 0.3, 3), "v": v, "split": "holdout", "source": "s", "ctl_brake": 0.0,
                          "stops": [{"id": "a", "cls": "stop_sign", "x": 0.0, "y": y}]}
                         for i, (y, v) in enumerate(zip(ys, vs))])
    edge = hold_at(-SE.LINE_TOL_M)
    assert edge["events"] == 1 and edge["missed"] == 0, edge["detail"]
    assert edge["detail"][0]["stop_distance_m"] == -SE.LINE_TOL_M, edge["detail"]
    past = hold_at(-SE.LINE_TOL_M - 0.001)
    assert past["events"] == 1 and past["missed"] == 1, past["detail"]
    ok("r3_stop_events_survivor_pins")


def r3_ctl_num_nonfinite_is_missing() -> None:
    """R3: ctl_targets._num maps NaN/+-inf (and 'nan'/'inf' strings) to None."""
    for v in (NAN, INF, -INF, "nan", "inf", "-inf"):
        assert CT._num(v) is None, v
    assert CT._num(2.5) == 2.5 and CT._num("3") == 3.0
    ok("r3_ctl_num_nonfinite_is_missing")


def stop_events_seeded_fuzz(n: int = 250) -> None:
    rng = random.Random(SEED + 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(n):
            rows = _approach(n=rng.randint(0, 60), cls=rng.choice(["stop_sign", "stop_line", "traffic_light"]),
                             x=rng.uniform(-20, 20), stop_at=rng.choice([None, 3.0, 5.0, 6.5]))
            for r in rows:
                if r["stops"][0]["cls"] == "traffic_light":
                    r["stops"][0]["state"] = rng.choice(["red", "yellow", "green", "unknown"])
                if rng.random() < 0.15:
                    r["stops"] = rng.choice([_junk(rng), [None], [{"id": "a", "y": _junk(rng), "cls": "stop_sign"}],
                                             [rng.choice([None, "z", 4])]])
                elif rng.random() < 0.1:
                    r["stops"][0]["x"] = _junk(rng)
                if rng.random() < 0.1:
                    r["ctl_brake"] = _junk(rng)
                if rng.random() < 0.1:
                    r["split"] = "train"
            rng.shuffle(rows) if rng.random() < 0.3 else None
            res = SE.score(rows)
            _no_nan(res)
            assert res["missed"] <= res["events"]
            assert SE.score(list(reversed(rows)))["events"] == res["events"]
    ok("stop_events_seeded_fuzz", str(n) + " drives")


def stop_events_hypothesis() -> None:
    @settings(max_examples=80, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(n=st.integers(0, 50), stop_at=st.one_of(st.none(), st.floats(0.0, 6.0)),
           speed=st.floats(0.0, 40.0, allow_nan=False), shift=st.floats(-100.0, 100.0))
    def prop(n: int, stop_at: float | None, speed: float, shift: float) -> None:
        rows = _approach(n=n, stop_at=stop_at)
        for r in rows:
            r["t"] = r["t"] + shift
            if r["v"] > 0:
                r["v"] = speed
        res = SE.score(rows)
        _no_nan(res)
        assert res["missed"] <= res["events"] <= 1
        if speed < SE.ENTRY_V_MPS:
            assert res["events"] == 0

    prop()
    ok("stop_events_hypothesis", "80 examples")


# ============================================================================
# ctl_targets
# ============================================================================

def _ctlrow(i: Any, t: float, **kw: Any) -> dict[str, Any]:
    r = {"i": i, "t": t, "segment": 0, "ego": {"sim_t": t, "speed_mps": 5.0, "yaw_rate": 0.01},
         "wheel": {"steer_ai": 0.1}, "pedals": {"throttle_ai": 0.3, "brake_ai": 0.0}}
    r.update(kw)
    return r


def ctl_contract_basics() -> None:
    full = [_ctlrow(i, i * 0.05) for i in range(240)]
    out, counts = CT.build_ctl(full, full)
    assert counts["rows"] == 240 and counts["valid"] == 240
    ctl, valid = out[100]
    assert ctl.shape == (3, CT.K) and valid.shape == (3, CT.K)
    assert np.all(valid == 1.0) and np.allclose(ctl[0], 0.1) and np.allclose(ctl[1], 0.3)
    assert CT.build_ctl([], [])[0] == {}
    cond = CT.build_cond(full, full)
    assert cond[0][1] == 0.0 and cond[5][1] == 1.0
    assert CT.row_controls(_ctlrow(0, 0.0))[1] is None
    assert CT.row_controls(_ctlrow(0, 0.0, wheel={"steer_ai": 1.5}))[1] == "range"
    assert CT.lag_stats([])["ok"] is False
    ok("ctl_contract_basics")


def b14_ctl_bigint_values_are_missing() -> None:
    assert CT._num(BIG) is None and CT._num(-BIG) is None
    full = [_ctlrow(i, i * 0.05, wheel={"steer_ai": BIG}) for i in range(5)]
    _out, counts = CT.build_ctl(full, full)
    assert counts["null"] == 5, counts
    assert CT.lag_stats([{"t": BIG, "cams": {"main": {"t": 0}}}])["n"] == 0
    assert CT.cond_from_row({"ego": {"speed_mps": BIG, "yaw_rate": 0.0}}) is None
    ok("b14_ctl_bigint_values_are_missing")


def b15_ctl_infinite_row_id_is_no_id() -> None:
    assert CT._row_id({"i": INF}) is None and CT._row_id({"i": -INF}) is None
    assert CT._row_id({"i": NAN}) is None and CT._row_id({"i": "7"}) == 7
    full = [_ctlrow(i, i * 0.05) for i in range(40)]
    _out, counts = CT.build_ctl([_ctlrow(INF, 0.0), *full], full)
    assert counts["rows"] == 40
    out, counts = CT.build_ctl(full, [_ctlrow(-INF, 0.0), *full])
    assert counts["rows"] == 40 and len(out) == 40
    cond = CT.build_cond([_ctlrow(INF, 0.0), *full], full)
    assert len(cond) == 40
    ok("b15_ctl_infinite_row_id_is_no_id")


def b16_ctl_lag_overflow_is_skipped() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st_ = CT.lag_stats([{"t": 1e308, "cams": {"main": {"t": -1e308}}},
                            {"t": 1.02, "cams": {"main": {"t": 1.0}}}])
    assert st_["n"] == 1 and abs(st_["median_ms"] - 20.0) < 1e-6, st_
    ok("b16_ctl_lag_overflow_is_skipped")


def b17_ctl_cond_float32_overflow_is_no_cond() -> None:
    ctl = {"wheel": {"steer_ai": 0.0}, "pedals": {"throttle_ai": 0.0, "brake_ai": 0.0}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert CT.cond_from_row({"ego": {"speed_mps": 1e308, "yaw_rate": 0.0}, **ctl}) is None
        assert CT.cond_from_row({"ego": {"speed_mps": 1.0, "yaw_rate": -1e308}, **ctl}) is None
        vec = CT.cond_from_row({"ego": {"speed_mps": 1e30, "yaw_rate": 1e30}, **ctl})
    assert vec is not None and np.all(np.isfinite(vec)) and vec.dtype == np.float32
    ok("b17_ctl_cond_float32_overflow_is_no_cond")


def b18_ctl_lane_verdict_nonfinite_is_unproven() -> None:
    assert CT.lane_verdict(NAN, 1.0) == "UNPROVEN"
    assert CT.lane_verdict(1.0, NAN) == "UNPROVEN"
    assert CT.lane_verdict(INF, 1.0) == "UNPROVEN"
    assert CT.lane_verdict(1.0, -INF) == "UNPROVEN"
    assert CT.lane_verdict(1.0, 1.0) == "PASS"
    assert CT.lane_verdict(1.06, 1.0) == "FAIL"
    assert CT.lane_verdict(None, 1.0) == "UNPROVEN"
    ok("b18_ctl_lane_verdict_nonfinite_is_unproven")


def ctl_seeded_fuzz(n: int = 120) -> None:
    rng = random.Random(SEED + 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(n):
            full: list[Any] = []
            t = 0.0
            for i in range(rng.randint(0, 80)):
                t += rng.choice([0.05, 0.05, 0.1, -0.05, 2.0, 0.0])
                row: Any = _ctlrow(i, t)
                if rng.random() < 0.2:
                    row["i"] = rng.choice([INF, NAN, None, str(i), BIG])
                if rng.random() < 0.2:
                    row["wheel"] = {"steer_ai": _junk(rng)}
                if rng.random() < 0.1:
                    row["ego"]["sim_t"] = _junk(rng)
                if rng.random() < 0.1:
                    row["ego"]["speed_mps"] = rng.choice([1e308, -1.0, BIG])
                if rng.random() < 0.1:
                    row["segment"] = rng.randint(0, 2)
                if rng.random() < 0.05:
                    row = _junk(rng)
                full.append(row)
            kept = [r for r in full if isinstance(r, dict)][: rng.randint(0, 80)]
            out, counts = CT.build_ctl(full, kept)
            for ctl, valid in out.values():
                assert ctl.shape == (3, CT.K) and np.all(np.isfinite(ctl))
                assert np.all(np.isin(valid, (0.0, 1.0)))
                assert np.all(ctl[valid < 0.5] == 0.0)
            cond = CT.build_cond(full, kept)
            for vec, flag in cond.values():
                assert vec.shape == (CT.COND_DIM,) and np.all(np.isfinite(vec)) and flag in (0.0, 1.0)
            lags = [{"t": _junk(rng), "cams": {"main": {"t": _junk(rng)}}} for _k in range(5)]
            ls = CT.lag_stats(lags)
            assert ls["median_ms"] is None or math.isfinite(ls["median_ms"])
    ok("ctl_seeded_fuzz", str(n) + " recordings")


def ctl_hypothesis() -> None:
    vals = st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.integers(-BIG, BIG), st.none())

    @settings(max_examples=120, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(speed=vals, yaw=vals, steer=vals, rid=vals, n=st.integers(0, 30))
    def prop(speed: Any, yaw: Any, steer: Any, rid: Any, n: int) -> None:
        full = [_ctlrow(i, i * 0.05) for i in range(n)]
        if full:
            full[0]["ego"]["speed_mps"] = speed
            full[0]["ego"]["yaw_rate"] = yaw
            full[0]["wheel"]["steer_ai"] = steer
            full[0]["i"] = rid if not isinstance(rid, float) or math.isfinite(rid) or True else rid
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, _counts = CT.build_ctl(full, full)
            CT.build_cond(full, full)
            CT.cond_from_row(full[0] if full else {})
        for ctl, valid in out.values():
            assert np.all(np.isfinite(ctl)) and np.all(np.isin(valid, (0.0, 1.0)))

    prop()
    ok("ctl_hypothesis", "120 examples")


# ============================================================================
# real clips (read-only) + budgets
# ============================================================================

def real_clip_vehicle_labels() -> None:
    total = 0
    found = False
    for clip in (CLIP000, CLIP015):
        if not clip.is_file():
            skip_check("real_clip_vehicle_labels:" + clip.parent.name, "clip not on this machine")
            continue
        found = True
        with clip.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                out = VL.traffic_object_labels(row, brake_light_head=True)
                _check_vehicle(out)
                if out:
                    total += int(out["object_valid"].sum())
    if found:
        assert total > 0
        ok("real_clip_vehicle_labels", str(total) + " labelled traffic boxes, all finite")


def budgets_and_imports(started: float) -> None:
    rss = _peak_rss_gb()
    assert rss < RSS_BUDGET_GB, rss
    assert "beamngpy" not in sys.modules, "beamngpy imported"
    elapsed = time.time() - started
    assert elapsed < 25.0 or os.environ.get("GVD_FUZZ_SLOW_OK"), "slow: %.1fs" % elapsed
    ok("budgets_and_imports", "peak RSS %.3f GB, %.2fs, beamngpy not imported, torch loaded=%s"
       % (rss, elapsed, "torch" in sys.modules))


def main() -> None:
    started = time.time()
    tests = [
        b01_vehicle_bigint_fields_do_not_raise,
        b02_vehicle_yaw_survives_large_ego_coords,
        b03_vehicle_huge_speed_is_dropped_not_inf,
        b04_vehicle_extreme_positions_never_store_inf_or_nan,
        vehicle_contract_basics,
        vehicle_seeded_fuzz,
        vehicle_yaw_matches_rotation_property,
        b05_intersection_bigint_stamps_and_distances,
        b06_intersection_non_list_bars_masked,
        b07_intersection_float32_overflow_distance_masked,
        b08_intersection_joined_arrays_sanitised,
        b09_intersection_torn_sidecar_and_bad_rows,
        intersection_seeded_fuzz,
        b10_stop_events_malformed_stops_do_not_raise,
        b11_stop_events_bad_brake_is_not_an_onset,
        b12_stop_events_nan_bearing_is_none,
        b13_stop_events_non_mapping_row_is_stop_event_error,
        r2_m1_stop_events_inf_bearing_is_none,
        r2_m2_stop_events_bigint_t_v_is_stop_event_error,
        r3_stop_events_survivor_pins,
        r3_ctl_num_nonfinite_is_missing,
        stop_events_contract_basics,
        stop_events_seeded_fuzz,
        b14_ctl_bigint_values_are_missing,
        b15_ctl_infinite_row_id_is_no_id,
        b16_ctl_lag_overflow_is_skipped,
        b17_ctl_cond_float32_overflow_is_no_cond,
        b18_ctl_lane_verdict_nonfinite_is_unproven,
        ctl_contract_basics,
        ctl_seeded_fuzz,
        real_clip_vehicle_labels,
        m_vehicle_boundaries,
        m_stop_events_boundaries,
        m_intersection_boundaries,
        m_ctl_cond_scale,
    ]
    for fn in tests:
        fn()
    for fn in (vehicle_hypothesis, intersection_hypothesis, stop_events_hypothesis, ctl_hypothesis):
        _hyp(fn)
    budgets_and_imports(started)
    print("test_train_labels_fuzz: %d/%d OK (%.2fs)" % (len(PASSED), len(PASSED), time.time() - started))



def test_train_labels_fuzz() -> None:
    main()


# ============================================================================
# Boundary / mutant-killing checks
# ============================================================================

def m_vehicle_boundaries() -> None:
    # float32 max itself is representable: kept, just past it: dropped.
    assert VL._fits_float32(F32_MAX) and VL._fits_float32(-F32_MAX)
    assert not VL._fits_float32(1e39)
    assert VL._speed([F32_MAX, 0.0]) == F32_MAX
    # A rotated direction whose component overflows is an unknown pose: world_to_ego
    # fails closed with None (signal_labels contract), which is no heading.
    c = math.sqrt(0.5)
    turned = VL.world_to_ego((1.5e308, 1.5e308), (0.0, 0.0), [c, c])
    assert turned is None, turned
    # ...but a finite rotated direction is still returned, both components finite.
    finite_turned = VL.world_to_ego((3.0, 1.0), (0.0, 0.0), [c, c])
    assert finite_turned is not None and all(math.isfinite(v) for v in finite_turned), finite_turned
    assert VL._yaw([1.5e308, 1.5e308], [0.0, 0.0], [c, c]) is None
    # Degenerate direction threshold is strict: length 5e-9 is dropped.
    assert VL._yaw([5e-9, 0.0], [0.0, 0.0], [0.0, 1.0]) is None
    assert VL._yaw([2e-8, 0.0], [0.0, 0.0], [0.0, 1.0]) is not None
    # No ego heading -> no yaw (None), so the box is dropped rather than labelled yaw 0.
    assert VL._yaw([1.0, 0.0], [0.0, 0.0], None) is None
    out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": None, "traffic": [_car()]})
    assert out == {} or int(out["object_valid"].sum()) == 0
    # Only the forward component overflows float32: still dropped.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": [0.0, 1.0],
                                        "traffic": [_car(pos=[1.0, 1e40]), _car(pos=[2.0, 5.0])]})
    assert int(out["object_valid"].sum()) == 1 and abs(float(out["objects"][0, 0]) - 2.0) < 1e-5, out["objects"][:2]
    # Only the right component overflows float32.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": [0.0, 1.0],
                                        "traffic": [_car(pos=[1e40, 5.0]), _car(pos=[2.0, 5.0])]})
    assert int(out["object_valid"].sum()) == 1 and abs(float(out["objects"][0, 0]) - 2.0) < 1e-5, out["objects"][:2]
    # A dropped extreme box does not stop the scan: a later good car is still labelled.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": [0.0, 1.0],
                                        "traffic": [_car(pos=[1e40, 1e40]), _car(pos=[3.0, 4.0]),
                                                     _car(vel=[1e308, 0.0]), _car(pos=[4.0, 4.0])]})
    assert int(out["object_valid"].sum()) == 2, out["object_valid"]
    # Non-numeric ego pose: no boxes, no exception.
    for bad in (["a", 0.0], "north", [BIG, 0]):
        out = VL.traffic_object_labels({"pos": [0.0, 0.0], "dir": bad, "traffic": [_car()]})
        assert int(out["object_valid"].sum()) == 0, bad
        out = VL.traffic_object_labels({"pos": bad, "dir": [0.0, 1.0], "traffic": [_car()]})
        assert int(out["object_valid"].sum()) == 0, bad
    ok("m_vehicle_boundaries")


def _fb_rows(ys: list[float], brakes: list[float]) -> list[dict[str, Any]]:
    return [{"t": i * 0.1, "v": 10.0, "split": "holdout", "source": "s", "ctl_brake": b,
             "stops": [{"id": "g", "cls": "stop_sign", "x": 0.0, "y": y}]} for i, (y, b) in enumerate(zip(ys, brakes))]


def m_stop_events_boundaries() -> None:
    # _in_window is inclusive on both ends: y = -1 and y = 40 still suppress a false brake.
    for y, want in ((-1.0, 0), (-1.001, 1), (40.0, 0), (40.001, 1), (0.0, 0)):
        rows = _fb_rows([20.0, y, y], [0.0, 0.0, 0.9])
        rows[1]["stops"] = []
        assert SE.score(rows)["false_brakes"] == want, (y, SE.score(rows)["false_brakes"])
    # brake == BRAKE_ON is not a brake.
    rows = _fb_rows([100.0, 100.0, 100.0], [0.0, SE.BRAKE_ON, 0.0])
    assert SE.score(rows)["false_brakes"] == 0
    rows = _fb_rows([100.0, 100.0, 100.0], [0.0, SE.BRAKE_ON + 1e-3, 0.0])
    assert SE.score(rows)["false_brakes"] == 1
    # Entry window: 0 < y <= 40.
    for y, want in ((40.0, 1), (40.001, 0), (0.0, 0), (0.5, 1)):
        rows = [{"t": i * 0.1, "v": 5.0, "split": "holdout", "source": "s",
                 "stops": [{"id": "a", "cls": "stop_sign", "x": 0.0, "y": y}]} for i in range(3)]
        assert SE.score(rows)["events"] == want, (y, SE.score(rows)["events"])
    # y == -LINE_TOL_M is still inside the approach window (strict < ends it).
    rows = _approach(stop_at=None)
    base = SE.score(rows)
    rows2 = [dict(r, stops=[dict(s) for s in r["stops"]]) for r in rows]
    rows2[-1]["stops"][0]["y"] = -SE.LINE_TOL_M
    assert SE.score(rows2)["events"] == base["events"] == 1
    # Entry target lookup picks the matching id even when another id comes first.
    rows = _approach()
    for r in rows:
        r["stops"] = [{"id": "other", "cls": "traffic_light", "state": "green", "x": 0.0, "y": 5.0}, *r["stops"]]
    res = SE.score(rows)
    ids = sorted(ev["id"] for ev in res["detail"])
    assert "a" in ids and res["detail"][[e["id"] for e in res["detail"]].index("a")]["cls"] == "stop_sign", res["detail"]
    # Non-finite y -> None (not 0.0), non-numeric brake -> None.
    assert SE._num("x") is None and SE._num(None) is None and SE._num(NAN) is None and SE._num("2.5") == 2.5
    ok("m_stop_events_boundaries")


def m_intersection_boundaries() -> None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "signs.jsonl").write_text('torn\n{"t": 1.0, "signs": [{"cls": "stop_sign"}]}\n{bad\n'
                                         '{"t": 2.0, "signs": []}\n', encoding="utf-8")
        rows = [{"t": 1.0}, {"t": 2.0}]
        counts = IL.attach_sign_labels(rows, default_root=d)
        assert counts["parsed"] == 2, counts
        Path(d, "stoplines.jsonl").write_text('{"t": 1.0, "bars": [{"src": "stop_line", "y_m": 4.0, "valid": true}]}\n',
                                             encoding="utf-8")
        rows = [5, {"t": 1.0}]
        counts = IL.attach_stop_lines(rows, default_root=d)
        assert counts["valid"] == 1 and float(rows[1]["stop_line"][0]) == 4.0, counts
        rows = [5, {"t": 1.0}]
        counts = IL.attach_sign_labels(rows, default_root=d)
        assert counts["absent"] == 1 and rows[1].get("signs") == [{"cls": "stop_sign"}], (counts, rows)
    v, m = IL.stop_line_arrays({"stop_line": [[5.0, 1.0], [6.0, 1.0]], "stop_line_valid": [1.0, 1.0]})
    assert list(v) == [5.0, 1.0], v
    ok("m_intersection_boundaries")


def m_ctl_cond_scale() -> None:
    vec = CT.cond_from_row({"ego": {"speed_mps": 15.0, "yaw_rate": 0.2}, "wheel": {"steer_ai": 0.0},
                            "pedals": {"throttle_ai": 0.0, "brake_ai": 0.0}})
    assert vec is not None and abs(float(vec[0]) - 0.5) < 1e-6, vec
    ok("m_ctl_cond_scale")

if __name__ == "__main__":
    main()
