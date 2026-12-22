#!/usr/bin/env python3
"""Adversarial fuzz + property tests for python/sensors/ (except route_intent.py) and python/nav/.

BREAKER method (swarm-4): invariants first, then attack them with Hypothesis (when
installed), a seeded deterministic fuzz (always) and extreme-value probes; pin every fixed bug.

Targets on origin/main: python/sensors/{__init__,cameras,extras,frame_slot,live_hold,
rig_overrides,tech}.py. python/sensors/route_intent.py is excluded (PR #400). python/nav/
does not exist on origin/main (python/nav/pin_router.py is introduced by open PR #398), so
there is nothing under python/nav/ to test here.

Runs without pytest (plain functions + __main__), ASCII-only output.

Fixed bugs pinned here (bNN_*):
  B1  tech._num / extras._num / cameras._as_float: int 10**400 raised OverflowError
  B2  extras radar: 0.0 distance / az / doppler dropped by `a or b` (0 m -> range, az 0 -> azimuth)
  B3  extras.parse_lidar_points: [[10**400,1,2],[1,2,3]] raised OverflowError
  B4  extras.parse_lidar_points: NaN / inf points kept
  B5  extras.parse_lidar_points: self-referencing dict raised RecursionError
  B6  extras.gps_from_world: NaN pose -> ok=True fix with NaN lon; 10**400 raised
  B7  extras.nav_hint_from_bundle: NaN lat -> mode hint, ok True, range_m 0.0; pin 10**400 raised
  B8  extras._lidar: lidar_mount 5 / max_points 'x' raised
  B9  extras.ref_ll: non-dict cfg raised AttributeError
  B10 tech.haversine_m: NaN input -> 0.0 m; lat 1e308 vs -1e308 -> ValueError
  B11 tech.heading_from_world_dir: NaN -> NaN, (inf, 1) -> 90 deg
  B12 tech.nav_heading_from_sources: gps_heading_deg 10**400 raised; NaN / inf returned
  B13 tech._norm: (1e200, 1e200, 0) -> (0, 0, 0)
  B14 tech.path_ego_to_world: NaN point / overflowing sum -> NaN / inf world point
  B15 frame_slot.bundle_frame_age_s: captured_at / now 10**400 raised OverflowError
  B16 frame_slot._unique_n: unique_gpu_n inf raised OverflowError
  B17 cameras._positive_div / _nonneg_int: inf raised OverflowError
  B18 live_hold._body_speed: vel (1e308, 1e308) -> inf; NaN speed returned; 10**400 raised
  B19 live_hold.RespawnWatch: NaN pos / speed / mono sample hid the next respawn / reset
  B20 live_hold.RespawnWatch: dt_s 'x' / 10**400, mono 10**400, pos 10**400 raised
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
import types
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

from python.sensors import cameras as CAM  # noqa: E402
from python.sensors import extras as EX  # noqa: E402
from python.sensors import frame_slot as FS  # noqa: E402
from python.sensors import live_hold as LH  # noqa: E402
from python.sensors import rig_overrides as RO  # noqa: E402
from python.sensors import tech as TECH  # noqa: E402

RSS_BUDGET_GB = 12.0
TIME_BUDGET_S = 20.0
NAN, INF = float("nan"), float("inf")
BIG = 10 ** 400
SEED = 20261222
VD = TECH.VehicleData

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


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _raises(fn: Any, *a: Any, **k: Any) -> type[BaseException] | None:
    try:
        fn(*a, **k)
    except BaseException as e:  # noqa: BLE001 - report which exception
        return type(e)
    return None


# ---------------------------------------------------------------- regressions
def b01_numeric_parsers_bigint() -> None:
    for f in (TECH._num, EX._num, CAM._as_float):
        for v in (BIG, -BIG):
            assert f(v) is None, (f.__module__, v)
        assert f(2.5) == 2.5 and f("3") == 3.0 and f(NAN) is None and f(INF) is None and f("x") is None
        assert f(True) == 1.0 and f(0) == 0.0
    # Callers of the parsers inherit the guard.
    assert EX.parse_radar_returns([{"distance": BIG}]) == [{"distance": None, "az": None, "doppler": None}]
    imu = EX.parse_imu_advanced({"acc": [BIG, 1, 2]})
    assert imu is not None and imu.gx is None and imu.gy == 1.0, imu
    assert CAM.camera_update_s({"update_s": BIG}, cid="main") == CAM.default_update_s("main")
    assert CAM.camera_clip_planes({"far_m": BIG}, cid="main") == (0.05, 300.0)
    b = EX.SensorBundle()
    b.gps = EX.GpsFix(lat=53.0, lon=8.0, ok=True)
    nav = EX.nav_hint_from_bundle(b, tech_cfg={"nav": {"pin_lat": BIG, "pin_lon": 8.1}})
    assert nav["pin"] is None and nav["range_m"] is None, nav
    ok("b01_numeric_parsers_bigint")


def b02_radar_zero_is_a_value() -> None:
    assert EX.parse_radar_returns([{"distance": 3, "az": 0.0, "azimuth": 1.0}])[0]["az"] == 0.0
    assert EX.parse_radar_returns([{"distance": 3, "doppler": 0.0, "velocity": 2.0}])[0]["doppler"] == 0.0
    assert EX.parse_radar_returns([{"distance": 0.0, "range": 7.0}])[0]["distance"] == 0.0
    assert EX.parse_radar_returns({"distance": 0.0, "range": 7.0})[0]["distance"] == 0.0
    assert EX.parse_radar_returns({"distance": 0.0})[0]["distance"] == 0.0
    # Missing / None still falls back to the alternate key.
    assert EX.parse_radar_returns([{"range": 7.0, "azimuth": 1.0, "velocity": 2.0}]) == [
        {"distance": 7.0, "az": 1.0, "doppler": 2.0}]
    assert EX.parse_radar_returns([{"distance": None, "range": 4.0}])[0]["distance"] == 4.0
    assert EX.parse_radar_returns({"range": 4.0})[0]["distance"] == 4.0
    assert EX.parse_radar_returns({"az": 1.0}) == []
    ok("b02_radar_zero_is_a_value")


def b03_lidar_bigint_point_skipped() -> None:
    assert EX.parse_lidar_points([[BIG, 1, 2], [1, 2, 3]]) == [(1.0, 2.0, 3.0)]
    assert EX.parse_lidar_points([[-BIG, 1, 2]]) == []
    assert EX.parse_lidar_points([{"x": BIG, "y": 1, "z": 2}, [1, 2, 3]]) == [(1.0, 2.0, 3.0)]
    ok("b03_lidar_bigint_point_skipped")


def b04_lidar_nonfinite_points_dropped() -> None:
    assert EX.parse_lidar_points([[NAN, 1, 2], [1, 2, 3]]) == [(1.0, 2.0, 3.0)]
    assert EX.parse_lidar_points([[INF, 1, 2]]) == []
    assert EX.parse_lidar_points([[1, -INF, 2], [4, 5, 6]]) == [(4.0, 5.0, 6.0)]
    assert EX.parse_lidar_points([{"x": NAN, "y": 1, "z": 2}, {"x": 1, "y": 2, "z": 3}]) == [(1.0, 2.0, 3.0)]
    assert EX.parse_lidar_points(np.array([[NAN, 0, 0], [1, 1, 1]])) == [(1.0, 1.0, 1.0)]
    # Finite points unchanged, flat layout unchanged.
    assert EX.parse_lidar_points({"pointCloud": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}) == [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]
    ok("b04_lidar_nonfinite_points_dropped")


def b05_lidar_cyclic_dict() -> None:
    d: dict[str, Any] = {}
    d["points"] = d
    assert EX.parse_lidar_points(d) == []
    a: dict[str, Any] = {}
    b: dict[str, Any] = {"points": a}
    a["pointCloud"] = b
    assert EX.parse_lidar_points(a) == []
    assert EX.parse_lidar_points({"points": {"points": [[1, 2, 3]]}}) == [(1.0, 2.0, 3.0)]
    ok("b05_lidar_cyclic_dict")


def b06_gps_from_world_bad_pose_missing() -> None:
    for pos in ((NAN, 1.0, 0.0), (1.0, INF, 0.0), (BIG, 1.0, 0.0), (1.0, -BIG, 0.0), ( "a", 1, 0), None):
        fix = EX.gps_from_world(pos, ref_lat=53.0, ref_lon=8.0, source="lua_pose")
        assert fix.ok is False and fix.lat is None and fix.lon is None and fix.source == "missing", (pos, fix)
    fix = EX.gps_from_world((1.0, 2.0, 0.0), ref_lat=53.0, ref_lon=8.0, source="lua_pose")
    assert fix.ok and fix.x == 1.0 and fix.y == 2.0 and _finite(fix.lat) and _finite(fix.lon)
    ex = EX.ExtraSensors(config={"imu": True, "gps": True})
    assert ex.poll(vdata=VD(pos=(BIG, 1.0, 0.0))).gps.ok is False
    assert ex.poll(vdata=VD(pos=(NAN, 1.0, 0.0))).gps.ok is False
    ok("b06_gps_from_world_bad_pose_missing")


def _bundle(lat: Any, lon: Any) -> Any:
    b = EX.SensorBundle()
    b.gps = EX.GpsFix(lat=lat, lon=lon, ok=True, source="tech")
    return b


def b07_nav_hint_nonfinite_fix() -> None:
    cfg = {"nav": {"pin_lat": 53.1, "pin_lon": 8.1}}
    for lat, lon in ((NAN, 8.0), (53.0, NAN), (INF, 8.0), (53.0, -INF)):
        nav = EX.nav_hint_from_bundle(_bundle(lat, lon), heading_deg=0.0, tech_cfg=cfg)
        assert nav["mode"] == "missing" and nav["gps"] is None, (lat, lon, nav)
    nav = EX.nav_hint_from_bundle(_bundle(53.0, 8.0), heading_deg=0.0, tech_cfg=cfg)
    assert nav["mode"] == "hint" and nav["range_m"] > 0 and _finite(nav["bearing_deg"])
    ok("b07_nav_hint_nonfinite_fix")


def b08_lidar_mount_malformed() -> None:
    s = types.SimpleNamespace(poll_lidar=lambda: [[1, 2, 3], [4, 5, 6]])
    for mount in (5, "x", [1], {"max_points": "x"}, {"max_points": [2]}, None, {"max_points": 1},
                  {"max_points": INF}, {"max_points": -INF}):
        scan = EX.ExtraSensors(config={"lidar": True, "lidar_mount": mount})._lidar(s)
        want = 1 if mount == {"max_points": 1} else 2
        assert len(scan.points) == want and scan.source == "tech", (mount, scan)
    ok("b08_lidar_mount_malformed")


def b09_ref_ll_non_dict_cfg() -> None:
    for cfg in ([], "x", 5, None.__class__):
        if cfg is None.__class__:
            continue
        assert EX.ref_ll(cfg) == (TECH.DEFAULT_REF_LAT, TECH.DEFAULT_REF_LON), cfg
    assert EX.ref_ll({"gps": {"ref_lat": 1.0, "ref_lon": 2.0}}) == (1.0, 2.0)
    ok("b09_ref_ll_non_dict_cfg")


def b10_haversine_nan_and_extremes() -> None:
    assert math.isnan(TECH.haversine_m(NAN, 0.0, 1.0, 1.0))
    assert math.isnan(TECH.haversine_m(0.0, 0.0, 1.0, NAN))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = TECH.haversine_m(1e308, 0.0, -1e308, 0.0)
        d2 = TECH.haversine_m(0.0, 1e308, 0.0, -1e308)
    assert _finite(d) and d > 0.0 and _finite(d2), (d, d2)
    # Normal values identical to the textbook formula.
    def ref(a1: float, o1: float, a2: float, o2: float) -> float:
        p1, p2 = math.radians(a1), math.radians(a2)
        h = (math.sin(math.radians(a2 - a1) / 2) ** 2
             + math.cos(p1) * math.cos(p2) * math.sin(math.radians(o2 - o1) / 2) ** 2)
        return 2 * TECH.EARTH_R_M * math.asin(math.sqrt(min(1.0, max(0.0, h))))
    rng = random.Random(SEED)
    for _ in range(500):
        args = (rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-90, 90), rng.uniform(-180, 180))
        assert TECH.haversine_m(*args) == ref(*args), args
    assert TECH.haversine_m(53, 8, 53, 8) == 0.0
    assert abs(TECH.haversine_m(0.0, 0.0, 1.0, 0.0) - TECH.EARTH_R_M * math.pi / 180.0) < 1e-6
    ok("b10_haversine_nan_and_extremes")


def b11_heading_nonfinite_direction() -> None:
    for d in ((NAN, 1.0, 0.0), (1.0, NAN, 0.0), (INF, 1.0, 0.0), (-INF, 0.0, 0.0), (0.0, INF, 0.0)):
        assert TECH.heading_from_world_dir(d) is None, d
    assert TECH.heading_from_world_dir((0.0, 1.0, 0.0)) == 0.0
    assert abs(TECH.heading_from_world_dir((1.0, 0.0, 0.0)) - 90.0) < 1e-6
    assert TECH.heading_from_world_dir((0.0, -1.0, 0.0)) == 180.0
    assert abs(TECH.heading_from_world_dir((1e308, 1e308, 0.0)) - 45.0) < 1e-9
    assert TECH.heading_from_world_dir((0.0, 0.0, 1.0)) is None
    assert TECH.heading_from_world_dir(None) is None
    ok("b11_heading_nonfinite_direction")


def b12_nav_heading_bad_gps_heading() -> None:
    for h in (BIG, -BIG, NAN, INF, -INF):
        got = TECH.nav_heading_from_sources(VD(gps_heading_deg=h, dir=(0.0, 1.0, 0.0)))
        assert got == 0.0, (h, got)  # falls back to the pose direction
        assert TECH.nav_heading_from_sources(VD(gps_heading_deg=h)) is None
    assert TECH.nav_heading_from_sources(VD(gps_heading_deg=123.0, dir=(0.0, 1.0, 0.0))) == 123.0
    assert TECH.nav_heading_from_sources(VD(gps_heading_deg="45")) == 45.0
    ok("b12_nav_heading_bad_gps_heading")


def b13_norm_huge_finite_vector() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for v in ((1e200, 1e200, 0.0), (1e308, -1e308, 1e308), (-1e300, 0.0, 0.0)):
            n = TECH._norm(*v)
            assert all(_finite(c) for c in n) and abs(math.sqrt(sum(c * c for c in n)) - 1.0) < 1e-6, (v, n)
        assert TECH._norm(1e200, 1e200, 0.0)[0] > 0.7
    assert TECH._norm(3.0, 4.0, 0.0) == (3.0 / (5.0 + 1e-9), 4.0 / (5.0 + 1e-9), 0.0)
    assert TECH._norm(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    ok("b13_norm_huge_finite_vector")


def b14_path_nonfinite_is_none() -> None:
    assert TECH.path_ego_to_world([{"x": 1e308, "y": 1e308}], (1e308, 0.0, 0.0), (0.0, 1.0, 0.0)) is None
    assert TECH.path_ego_to_world([{"x": NAN}], (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) is None
    assert TECH.path_ego_to_world([{"x": 1.0}], (0.0, INF, 0.0), (0.0, 1.0, 0.0)) is None
    assert TECH.path_ego_to_world([{"x": 1.0, "y": 2.0}], (0.0, 0.0, 0.0), (NAN, 1.0, 0.0)) is None
    w = TECH.path_ego_to_world([{"x": 1.0, "y": 2.0, "z": 0.0}], (10.0, 20.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert w is not None and abs(w[0]["x"] - 11.0) < 1e-6 and abs(w[0]["y"] - 22.0) < 1e-6, w
    assert TECH.path_ego_to_world([], (0, 0, 0), (0, 1, 0)) is None
    ok("b14_path_nonfinite_is_none")


def b15_frame_age_bigint() -> None:
    B = types.SimpleNamespace
    for raw in (BIG, -BIG):
        assert FS.bundle_frame_age_s(B(captured_at=raw), now=5.0) == INF
        assert FS.bundle_frame_age_s(B(captured_at=1.0), now=raw) == INF
    assert FS.bundle_frame_age_s(B(captured_at=10.0), now=10.5) == 0.5
    assert FS.bundle_frame_age_s(B(captured_at=0.0), now=10.5) == INF
    assert FS.bundle_frame_age_s(B(captured_at=NAN), now=10.5) == INF
    assert FS.bundle_frame_age_s(B(captured_at="x"), now=10.5) == INF
    assert FS.bundle_frame_age_s(B(captured_at=10.0), now=NAN) == INF
    ok("b15_frame_age_bigint")


def b16_unique_count_nonfinite() -> None:
    for n in (INF, -INF, NAN, "x", None):
        assert FS._unique_n(types.SimpleNamespace(unique_gpu_n=n)) == 0, n
    assert FS._unique_n(types.SimpleNamespace(unique_gpu_n=3)) == 3
    prev = types.SimpleNamespace(unique_gpu_n=INF, unique_gpu_ids=None)
    new = types.SimpleNamespace(unique_gpu_n=0)
    assert FS.carry_untaken_unique(prev, new) is new and new.unique_gpu_n == 0
    prev = CAM.CameraFrameBundle(unique_gpu_n=2, unique_gpu_ids=("main",))
    new2 = CAM.CameraFrameBundle(unique_gpu_n=0, note="unique=0")
    FS.carry_untaken_unique(prev, new2)
    assert new2.unique_gpu_n == 2 and new2.note == "unique=2"
    ok("b16_unique_count_nonfinite")


def b17_camera_div_phase_inf() -> None:
    for v in (INF, -INF):
        assert CAM._positive_div(v, 3) == 3 and CAM._nonneg_int(v, 4) == 4
        assert CAM.camera_grab_div("wide", {"wide_grab_div": v}) == CAM.camera_grab_div("wide", {})
        assert CAM.camera_grab_phase("repeatL", {"repeat_grab_phase": v}) == CAM.camera_grab_phase("repeatL", {})
        assert CAM.grab_wheel({"wide_grab_div": v}) == CAM.grab_wheel({})
    assert CAM._positive_div(0, 3) == 3 and CAM._positive_div(2, 3) == 2 and CAM._positive_div("x", 3) == 3
    assert CAM._nonneg_int(-1, 4) == 4 and CAM._nonneg_int(0, 4) == 0
    ok("b17_camera_div_phase_inf")


def b18_body_speed_extremes() -> None:
    S = types.SimpleNamespace
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = LH._body_speed(S(vel=[1e308, 1e308, 0.0], speed_mps=None))
    assert s is not None and _finite(s) and abs(s / 1e308 - math.sqrt(2)) < 1e-9, s
    assert LH._body_speed(S(vel=[3.0, 4.0, 0.0], speed_mps=None)) == 5.0
    assert LH._body_speed(S(vel=[NAN, 0.0, 0.0], speed_mps=3.0)) == 3.0
    assert LH._body_speed(S(vel=[NAN, 0.0, 0.0], speed_mps=None)) is None
    assert LH._body_speed(S(vel=None, speed_mps=NAN)) is None
    assert LH._body_speed(S(vel=None, speed_mps=-4.0)) == 4.0
    assert LH._body_speed(S(vel=[BIG, 0.0, 0.0], speed_mps=2.0)) == 2.0
    assert LH._body_speed(S(vel=None, speed_mps=BIG)) is None
    assert LH._body_speed(S(vel="abc", speed_mps=None)) is None
    ok("b18_body_speed_extremes")


def _seq(samples: list[tuple[Any, Any, Any]]) -> list[Any]:
    w = LH.RespawnWatch()
    out = []
    for vd, dt, mono in samples:
        out.append(w.observe(vd, dt, mono=mono))
    return out


def _v(p: Any, v: float, **k: Any) -> Any:
    return VD(vid="a", connected=True, pos=p, vel=(v, 0.0, 0.0), **k)


def b19_respawn_bad_sample_does_not_hide_next() -> None:
    base_reset = _seq([(_v((0, 0, 0), 5), 0.1, 1.0), (_v((0.5, 0, 0), 0), 0.1, 1.1)])
    assert base_reset[1] is not None and base_reset[1].startswith("reset dv"), base_reset
    for bad_mono in (NAN, INF, -INF):
        got = _seq([(_v((0, 0, 0), 5), 0.1, 1.0), (_v((0.25, 0, 0), 5), 0.1, bad_mono), (_v((0.5, 0, 0), 0), 0.1, 1.2)])
        assert got[2] is not None and got[2].startswith("reset dv"), (bad_mono, got)
    got = _seq([(_v((0, 0, 0), 5), 0.1, 1.0), (_v((0.25, 0, 0), NAN), 0.1, 1.1), (_v((0.5, 0, 0), 0), 0.1, 1.2)])
    assert got[2] is not None and got[2].startswith("reset dv"), got
    got = _seq([(_v((0, 0, 0), 5), 0.1, 1.0), (_v((NAN, 0, 0), 5), 0.1, 1.1), (_v((50, 0, 0), 5), 0.1, 1.2)])
    assert got[2] == "jump 50.0 m", got
    got = _seq([(_v((0, 0, 0), 5), 0.1, 1.0), (_v((INF, 0, 0), 5), 0.1, 1.1), (_v((50, 0, 0), 5), 0.1, 1.2)])
    assert got[2] == "jump 50.0 m", got
    # A NaN wheelspeed falls back to the body speed instead of poisoning the jump test.
    got = _seq([(_v((0, 0, 0), 5, speed_mps=5.0), 0.1, 1.0), (_v((0.5, 0, 0), 5, speed_mps=NAN), 0.1, 1.1),
                (_v((30, 0, 0), 5, speed_mps=5.0), 0.1, 1.2)])
    assert got[2] == "jump 29.5 m", got
    # Normal driving never trips it.
    drive = [(_v((0, 0.1 * i * 10, 0), 10), 0.1, 1.0 + 0.1 * i) for i in range(20)]
    assert all(r is None for r in _seq(drive))
    ok("b19_respawn_bad_sample_does_not_hide_next")


def b20_respawn_bad_types_do_not_raise() -> None:
    for dt, mono in (("x", None), (BIG, None), (None, BIG), ([1], None), (None, "x"), ({}, None)):
        w = LH.RespawnWatch()
        assert w.observe(_v((0, 0, 0), 5), 0.1, mono=1.0) is None
        assert w.observe(_v((0.5, 0, 0), 5), dt, mono=mono) is None, (dt, mono)
    w = LH.RespawnWatch()
    assert w.observe(_v((BIG, 0, 0), 5), 0.1, 1.0) is None
    assert w.observe(_v((0, 0, 0), 5), 0.1, 1.1) is None
    assert w.observe(_v(("a", 0, 0), 5), 0.1, 1.2) is None
    assert w.observe(_v((0.5, 0), 5), 0.1, 1.3) is None
    ok("b20_respawn_bad_types_do_not_raise")


# ---------------------------------------------------------------- properties
def contract_basics() -> None:
    assert TECH.gvd_to_bng_vehicle(1.0, 2.0, 3.0) == (-1.0, -2.0, 3.0)
    assert TECH.bng_to_gvd_vehicle(*TECH.gvd_to_bng_vehicle(1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)
    assert FS.percentile([], 0.5) == 0.0 and FS.percentile([4.0], 0.9) == 4.0
    assert FS.percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert LH.pass_stamp(10.05, 10.0) == 10.0 and LH.pass_stamp(None, 10.0) is None
    assert RO.rig_model(None, None) == "etk800"
    assert CAM.camera_clip_planes({}, cid="narrow") == (0.05, 800.0)
    stub = CAM.StubBackend()
    stub.open()
    b = stub.grab()
    assert CAM.bundle_tick_frames(b) == {} and b.main_bgr() is None  # stub has no cameras
    img = np.zeros((2, 2, 3), np.uint8)
    b2 = CAM.CameraFrameBundle(frames={"main": img, "wide": img}, timestamps={"main": 1.0, "wide": 1.0})
    assert set(CAM.bundle_tick_frames(b2)) == {"main", "wide", "cam_main"} and b2.main_bgr() is img
    stub.close()
    slot = FS.LatestFrameSlot()
    assert slot.take() is None
    slot.put(CAM.CameraFrameBundle())
    assert slot.take() is not None and slot.dropped == 0
    ok("contract_basics")


def _hav_ref(a1: float, o1: float, a2: float, o2: float) -> float:
    p1, p2 = math.radians(a1), math.radians(a2)
    dp, dl = math.radians(a2) - p1, math.radians(o2) - math.radians(o1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * TECH.EARTH_R_M * math.asin(math.sqrt(min(1.0, max(0.0, h))))


def seeded_fuzz() -> None:
    rng = random.Random(SEED)
    junk = [None, "x", "", True, False, BIG, -BIG, NAN, INF, -INF, 1e308, -1e308, [], {}, [1], "nan", b"1", 0, -1]

    def pick() -> Any:
        return rng.choice(junk) if rng.random() < 0.5 else rng.uniform(-1e6, 1e6)

    n = 0
    for _ in range(1500):
        n += 1
        v = pick()
        for f in (TECH._num, EX._num, CAM._as_float):
            r = f(v)
            assert r is None or _finite(r), (v, r)
        # wrap180 range and periodicity on finite input
        d = rng.uniform(-1e5, 1e5)
        w = TECH.wrap180(d)
        assert -180.0 <= w <= 180.0, (d, w)
        # heading finite or None
        h = TECH.heading_from_world_dir((pick() if rng.random() < 0.3 else d, rng.uniform(-10, 10), 0.0))
        assert h is None or (0.0 <= h < 360.0), h
        # haversine: finite inputs -> finite, >= 0, symmetric, <= half circumference
        a = (rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-90, 90), rng.uniform(-180, 180))
        dm = TECH.haversine_m(*a)
        assert _finite(dm) and dm >= 0.0 and dm <= math.pi * TECH.EARTH_R_M + 1e-6, (a, dm)
        assert abs(dm - TECH.haversine_m(a[2], a[3], a[0], a[1])) < 1e-6
        # lidar: every returned point finite; never raises on junk rows
        rows = [[pick(), pick(), pick()] for _ in range(rng.randint(0, 5))]
        pts = EX.parse_lidar_points(rows)
        assert all(_finite(c) for p in pts for c in p), pts
        pts = EX.parse_lidar_points([{"x": pick(), "y": pick(), "z": pick()} for _ in range(3)] + [[1, 2, 3]])
        assert all(_finite(c) for p in pts for c in p), pts
        # radar: zeros preserved
        z = EX.parse_radar_returns([{"distance": 0.0, "az": 0.0, "doppler": 0.0, "range": 9.0}])
        assert z == [{"distance": 0.0, "az": 0.0, "doppler": 0.0}]
        # percentile within range
        vals = [rng.uniform(-100, 100) for _ in range(rng.randint(1, 20))]
        pc = FS.percentile(vals, rng.random())
        assert min(vals) <= pc <= max(vals)
        # frame age never raises on junk
        age = FS.bundle_frame_age_s(types.SimpleNamespace(captured_at=pick()), pick())
        assert isinstance(age, float)
        # respawn watch never raises on junk samples
        w2 = LH.RespawnWatch()
        for k in range(4):
            w2.observe(VD(vid="a", connected=True, pos=(pick(), pick(), pick()), vel=(pick(), 0, 0),
                          speed_mps=pick()), pick(), mono=pick())
        # rig overrides never mutate the input
        cfg = {"cameras": [{"id": "main", "x": 1}], "vehicle_overrides": {"sbr": {"main": {"x": 2}}}}
        out = RO.rig_for_model(cfg, "sbr")
        assert cfg["cameras"][0]["x"] == 1 and "vehicle_overrides" not in out
    ok("seeded_fuzz", "%d rounds" % n)


def respawn_noise_fuzz() -> None:
    """Random drives with respawns/resets; junk samples (NaN pos, bad dt/mono types) never raise and
    every returned reason is None or a str. Clean drives with a planted 50 m jump are always caught."""
    rng = random.Random(SEED + 1)
    junk = [None, "x", BIG, [], {}, NAN, INF]
    caught = 0
    for _ in range(300):
        w = LH.RespawnWatch()
        x = y = 0.0
        speed = rng.uniform(0, 20)
        t = 1.0
        for _i in range(12):
            t += 0.1
            x += speed * 0.1
            r = w.observe(_v((x, y, 0.0), speed), 0.1, mono=t)
            assert r is None or isinstance(r, str)
            if rng.random() < 0.3:
                r = w.observe(_v((rng.choice(junk), 0.0, 0.0), rng.choice((speed, NAN))), rng.choice(junk),
                              mono=rng.choice((t, NAN, None)))
                assert r is None or isinstance(r, str)
        x += 50.0
        t += 0.1
        r = w.observe(_v((x, y, 0.0), speed), 0.1, mono=t)
        assert r is not None and r.startswith("jump"), r
        caught += 1
    ok("respawn_noise_fuzz", "%d drives, planted jump caught %d" % (caught, caught))


def hypothesis_properties() -> None:
    finite = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6)
    angle = st.floats(allow_nan=False, allow_infinity=False, min_value=-180, max_value=180)
    lat = st.floats(allow_nan=False, allow_infinity=False, min_value=-90, max_value=90)

    @settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))
    @given(st.lists(st.one_of(finite, st.just(NAN), st.just(INF), st.integers(-(10 ** 400), 10 ** 400)), max_size=6),
           lat, angle, lat, angle)
    def prop(coords: list[Any], a1: float, o1: float, a2: float, o2: float) -> None:
        pts = EX.parse_lidar_points([coords[i:i + 3] for i in range(0, len(coords) - 2, 3)])
        assert all(_finite(c) for p in pts for c in p)
        d = TECH.haversine_m(a1, o1, a2, o2)
        assert _finite(d) and d >= 0.0
        assert abs(d - _hav_ref(a1, o1, a2, o2)) <= 1e-6 * max(1.0, d)

    prop()
    ok("hypothesis_properties", "150 examples")


def budgets_and_imports(started: float) -> None:
    rss = _peak_rss_gb()
    elapsed = time.time() - started
    assert rss < RSS_BUDGET_GB, rss
    assert elapsed < TIME_BUDGET_S, elapsed
    assert "beamngpy" not in sys.modules, "beamngpy imported"
    assert "torch" not in sys.modules, "torch imported"
    ok("budgets_and_imports", "peak RSS %.3f GB, %.2fs, beamngpy/torch not imported" % (rss, elapsed))


# ------------------------------------------------ mutation-killing boundary checks
def m_exception_classes_and_signature() -> None:
    # cameras._nonneg_int: ValueError ('x') and TypeError (None / list) -> default
    for v in ("x", None, [], {}):
        assert CAM._nonneg_int(v, 4) == 4, v
    assert CAM._nonneg_int("2", 4) == 2
    # extras.gps_from_world: TypeError (non-subscriptable / None coord) and IndexError (short pos) -> missing
    for pos in (5, (None, 1.0, 0.0), (1.0, None, 0.0), (1.0,), (), "ab"[:0]):
        fix = EX.gps_from_world(pos, ref_lat=53.0, ref_lon=8.0, source="s")
        assert fix.ok is False and fix.source == "missing", (pos, fix)
    fix = EX.gps_from_world(("1.5", "2", 0.0), ref_lat=53.0, ref_lon=8.0, source="s")
    assert fix.ok is True and fix.x == 1.5
    # parse_lidar_points: limit and _seen stay keyword-only
    assert _raises(EX.parse_lidar_points, [[1, 2, 3]], 2) is TypeError
    assert _raises(EX.parse_lidar_points, [[1, 2, 3]], 2, frozenset()) is TypeError
    # frame_slot.percentile keeps origin/main's contract (R2 m1): an int sample too large for float
    # raises OverflowError, and p is only converted for 2+ samples, so a bad p on empty / 1-item
    # input is ignored and the early return value comes back.
    for vals in ([1.0, BIG], [BIG], [-BIG, 2.0], [-BIG]):
        assert _raises(FS.percentile, vals, 0.5) is OverflowError, vals
    assert _raises(FS.percentile, [BIG], "x") is OverflowError  # sample error wins over bad p
    assert FS.percentile([], "x") == 0.0 and FS.percentile([], BIG) == 0.0
    assert FS.percentile([], None) == 0.0 and FS.percentile([1.0], "x") == 1.0
    assert FS.percentile([1.0], BIG) == 1.0 and FS.percentile([4.0], None) == 4.0
    assert _raises(FS.percentile, [1.0, 2.0], "x") is ValueError
    assert _raises(FS.percentile, [1.0, 2.0], BIG) is OverflowError
    assert _raises(FS.percentile, [1.0, 2.0], None) is TypeError
    assert FS.percentile([1.0, 3.0], 0.5) == 2.0
    # unsorted samples are sorted before interpolating
    assert FS.percentile([3.0, 1.0, 2.0], 0.5) == 2.0 and FS.percentile([5.0, 1.0], 0.25) == 2.0
    ok("m_exception_classes_and_signature")


# ------------------------------------------- mutation-killing boundary checks (round 2)
def _st(samples: list[tuple[Any, Any, Any]]) -> tuple[list[Any], Any]:
    w = LH.RespawnWatch()
    out = [w.observe(vd, dt, mono=mono) for vd, dt, mono in samples]
    return out, w


def _vv(p: Any, vel: Any, **k: Any) -> Any:
    return VD(vid="a", connected=True, pos=p, vel=vel, **k)


class _NoSlice(list):
    def __getitem__(self, k: Any) -> Any:
        if isinstance(k, slice):
            raise IndexError("slice refused")
        return list.__getitem__(self, k)


def m_boundary_checks_round2() -> None:
    S = types.SimpleNamespace
    O = (0.0, 0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # frame_slot.percentile clamps p into [0, 1]
        assert FS.percentile([0.0, 10.0, 20.0], 2.0) == 20.0
        assert FS.percentile([0.0, 10.0, 20.0], 1.5) == 20.0
        assert FS.percentile([0.0, 10.0, 20.0], -1.0) == 0.0
        assert FS.percentile([0.0, 10.0, 20.0], -0.25) == 0.0
        # frame_slot._unique_n: TypeError from a non-numeric count -> 0
        for n in ([], {}, object()):
            assert FS._unique_n(S(unique_gpu_n=n)) == 0
        # live_hold._body_speed uses the first three velocity components only
        assert LH._body_speed(S(vel=[0.0, 0.0, 5.0], speed_mps=None)) == 5.0
        assert LH._body_speed(S(vel=[3.0, 4.0, 0.0, 12.0], speed_mps=None)) == 5.0
        # IndexError while reading vel falls back to wheelspeed; a KeyError is not swallowed
        assert LH._body_speed(S(vel=_NoSlice([3.0, 4.0, 0.0]), speed_mps=7.0)) == 7.0
        assert _raises(LH._body_speed, S(vel={"a": 1}, speed_mps=7.0)) is KeyError
        # mono is parsed and stored
        _o, w = _st([(_v(O, 5), 0.1, "1.0")])
        assert w.mono == 1.0
        _o, w = _st([(_v(O, 5), 0.1, 1.0), (_v((0.5, 0, 0), 5), 0.1, 1.1)])
        assert w.mono == 1.1
        got = _seq([(_v(O, 5), 0.1, 2.0), (_v((0.5, 0, 0), 0), 0.1, 1.5)])
        assert got == [None, None], got  # clock going backwards: dt clamps to 0, no reset check
        # an unparsable mono falls back to dt_s and is not stored
        got, w = _st([(_v(O, 5), 0.1, 1.0), (_v((0.25, 0, 0), 5), 0.1, "x"), (_v((0.5, 0, 0), 0), 0.1, 1.2)])
        assert got[2] is not None and got[2].startswith("reset dv") and "200 ms" in got[2], got
        assert w.mono == 1.2
        # first sample without mono: dt_s is used on the next one
        got = _seq([(_v(O, 5), 0.1, None), (_v((0.5, 0, 0), 0), 0.1, 5.0)])
        assert got[1] is not None and got[1].startswith("reset dv"), got
        # dt_s None means dt 0
        got = _seq([(_v(O, 5), None, None), (_v((0.5, 0, 0), 0), None, None), (_v((3.0, 0, 0), 0), None, None)])
        assert got == [None, None, None], got
        # non-finite / unparsable dt_s means dt 0 (reset checks need dt > 0)
        for bad in (INF, "x"):
            got = _seq([(_v(O, 0), 0.1, None), (_v((0.5, 0, 0), 20), bad, None)])
            assert got == [None, None], (bad, got)
        # positions: y / z components count, missing pos does not invent (0, 0, 0)
        assert _seq([(_v(O, 5), 0.1, 1.0), (_v((0.0, 50.0, 0.0), 5), 0.1, 1.1)])[1] == "jump 50.0 m"
        assert _seq([(_v(O, 5), 0.1, 1.0), (_v((0.0, 0.0, 50.0), 5), 0.1, 1.1)])[1] == "jump 50.0 m"
        got, w = _st([(_vv(None, (5, 0, 0)), 0.1, 1.0), (_v((50.0, 0, 0), 5), 0.1, 1.1)])
        assert got == [None, None] and w.pos == (50.0, 0.0, 0.0), (got, w.pos)
        got, w = _st([(_v(O, 5), 0.1, 1.0), (_v((0.0, 0.0), 5), 0.1, 1.1)])
        assert got == [None, None] and w.pos == O, (got, w.pos)
        # overflowed jump: scaled fallback gives the true (finite or inf) distance
        got = _seq([(_v(O, 0), 0.1, 1.0), (_v((1e308, -1e308, 1e308), 0), 0.1, 1.1)])
        assert got[1] is not None and got[1].startswith("jump 1732050807568877") and "inf" not in got[1], got
        for a, b in ((O, (0.0, 0.0, 1e200)), ((0.0, 0.0, 1e200), O), ((0.0, 0.0, 1.0), (0.0, 0.0, 1e200))):
            got = _seq([(_v(a, 5), 0.1, 1.0), (_v(b, 5), 0.1, 1.1)])
            assert got[1] is not None and got[1].startswith("jump 9999999999999999") and "inf" not in got[1], (a, b, got)
        got = _seq([(_v((1e308, 1e308, 0.0), 5), 0.1, 1.0), (_v((-1e308, -1e308, 0.0), 5), 0.1, 1.1)])
        assert got[1] == "jump inf m", got
        # wheelspeed is the jump reference when present; bad / inf wheelspeed falls back to body speed
        got = _seq([(_v(O, 20, speed_mps=0.0), 0.1, 1.0), (_v((10.5, 0, 0), 20, speed_mps=0.0), 0.1, 1.1)])
        assert got[1] == "jump 10.5 m", got
        for bad in ("x", [1], BIG, INF, NAN):
            got = _seq([(_v(O, 5, speed_mps=5.0), 0.1, 1.0), (_v((30.0, 0, 0), 5, speed_mps=bad), 0.1, 1.1)])
            assert got[1] == "jump 30.0 m", (bad, got)
        # tech._norm overflow branch
        n = TECH._norm(1e200, 2e200, 0.0)
        assert abs(n[0] - 1.0 / math.sqrt(5.0)) < 1e-8 and abs(n[1] - 2.0 / math.sqrt(5.0)) < 1e-8, n
        n = TECH._norm(0.0, 1e300, -1e200)
        assert n[0] == 0.0 and abs(n[1] - 1.0) < 1e-8, n
        assert TECH._norm(1e300, 0.0, 0.0) == (0.9999999989999999, 0.0, 0.0)
        assert TECH._norm(1e200, 1e200, 0.0) == (0.7071067806865474, 0.7071067806865474, 0.0)
        # tech.haversine_m with overflowing longitude difference
        assert TECH.haversine_m(0.0, 1e308, 0.0, -1e308) == 16937192.687660966
        assert TECH.haversine_m(10.0, 1e308, 20.0, -1e308) == 15508844.78683728
        # heading: short / non-numeric direction -> None (IndexError path)
        assert TECH.heading_from_world_dir((1.0,)) is None
        assert TECH.heading_from_world_dir(()) is None
        assert TECH.heading_from_world_dir(("a", 1.0)) is None
        # nav heading: bad gps heading type / value falls back to the pose direction
        assert TECH.nav_heading_from_sources(VD(gps_heading_deg=[1], dir=(1.0, 0.0, 0.0))) == 90.0
        assert TECH.nav_heading_from_sources(VD(gps_heading_deg="abc", dir=(1.0, 0.0, 0.0))) == 90.0
    ok("m_boundary_checks_round2")


# ------------------------------------------- R2: pin Skeptic 2 surviving mutants E11 / L08 / T03
def r2_mutant_pins() -> None:
    # E11: single-dict radar branch keeps a real 0.0 az / doppler over the alternate key
    r = EX.parse_radar_returns({"distance": 3, "az": 0.0, "azimuth": 1.0, "doppler": 0.0, "velocity": 1.0})
    assert len(r) == 1 and r[0]["az"] == 0.0 and r[0]["doppler"] == 0.0, r
    r = EX.parse_radar_returns({"distance": 3, "az": 0.0, "azimuth": 1.0})
    assert r[0]["az"] == 0.0, r
    r = EX.parse_radar_returns({"distance": 3, "doppler": 0.0, "velocity": 2.0})
    assert r[0]["doppler"] == 0.0, r
    # missing / None primary key still falls back on the single-dict branch
    r = EX.parse_radar_returns({"distance": 3, "azimuth": 1.0, "doppler": None, "velocity": 2.0})
    assert r[0]["az"] == 1.0 and r[0]["doppler"] == 2.0, r
    # L08: dt_s inf (mono None) clamps dt to 0, so a >10 m jump is still a respawn
    for bad_dt in (INF, -INF):
        got = _seq([(_v((0, 0, 0), 5), bad_dt, None), (_v((30, 0, 0), 5), bad_dt, None)])
        assert got == [None, "jump 30.0 m"], (bad_dt, got)
    got = _seq([(_v((0, 0, 0), 5), INF, None), (_v((0.2, 0, 0), 5), INF, None), (_v((30, 0, 0), 5), INF, None)])
    assert got[2] == "jump 29.8 m", got
    # T03: an inf component is not a huge finite vector; _norm keeps its plain division result
    for args, want_nan in (((INF, 1.0, 0.0), 0), ((1.0, -INF, 0.0), 1), ((-INF, 2.0, 3.0), 0),
                           ((1.0, 0.0, INF), 2)):
        n = TECH._norm(*args)
        assert math.isnan(n[want_nan]), (args, n)
        assert all(n[i] == 0.0 for i in range(3) if i != want_nan), (args, n)
    n = TECH._norm(INF, 1.0, 0.0)
    assert math.isnan(n[0]) and n[1] == 0.0 and n[2] == 0.0, n
    ok("r2_mutant_pins")


TESTS = [
    b01_numeric_parsers_bigint,
    b02_radar_zero_is_a_value,
    b03_lidar_bigint_point_skipped,
    b04_lidar_nonfinite_points_dropped,
    b05_lidar_cyclic_dict,
    b06_gps_from_world_bad_pose_missing,
    b07_nav_hint_nonfinite_fix,
    b08_lidar_mount_malformed,
    b09_ref_ll_non_dict_cfg,
    b10_haversine_nan_and_extremes,
    b11_heading_nonfinite_direction,
    b12_nav_heading_bad_gps_heading,
    b13_norm_huge_finite_vector,
    b14_path_nonfinite_is_none,
    b15_frame_age_bigint,
    b16_unique_count_nonfinite,
    b17_camera_div_phase_inf,
    b18_body_speed_extremes,
    b19_respawn_bad_sample_does_not_hide_next,
    b20_respawn_bad_types_do_not_raise,
    contract_basics,
    seeded_fuzz,
    respawn_noise_fuzz,
    m_exception_classes_and_signature,
    m_boundary_checks_round2,
    r2_mutant_pins,
]


def main() -> None:
    started = time.time()
    for fn in TESTS:
        fn()
    _hyp(hypothesis_properties)
    budgets_and_imports(started)
    print("test_sensors_nav_fuzz: %d/%d OK (%.2fs)" % (len(PASSED), len(PASSED), time.time() - started))


def test_sensors_nav_fuzz() -> None:
    main()


if __name__ == "__main__":
    main()
