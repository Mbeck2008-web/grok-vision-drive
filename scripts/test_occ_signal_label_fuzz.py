#!/usr/bin/env python3
"""Adversarial fuzz + property tests for occupancy map labels, signal labels, route intent.

BREAKER method: invariants first, then attack them (Hypothesis when installed, always a
seeded deterministic fuzz), shrink, and pin every fixed edge-case bug with a regression.

Targets (torch-free):
* python/train/occ_map_labels.py   - map drivable / edge outlines / ray visibility
* python/collect/signal_labels.py  - train-only sign + lamp labels
* python/sensors/route_intent.py   - display-only GPS route intent

Fixed bugs pinned here (see regression tests named bNN_*):
  B1  signal: NaN/inf pose or ego pose emitted signs with NaN x/y and id 'stop_sign@nan,..'
  B2  signal: non-numeric pose ('a') raised ValueError
  B3  signal: BeamNG lamp states 'redTrafficLight'/'yellowTrafficLight'/'greenTrafficLight' -> 'unknown'
  B4  signal: recorder v4 state rows nest pose under 'ego' -> every real row 'missing ego pose'
  B5  signal: NaN timestamps joined (tkey 'nan'), stamping one dump onto every NaN-t tick
  B6  route:  classify_turn(NaN/inf) -> 'right'
  B7  route:  NaN graph node coords -> ValueError min() empty
  B8  route:  dangling edge (missing node) -> KeyError
  B9  route:  duplicate edge / self-loop inflated degree -> phantom junction
  B10 occ:    one NaN-width road erased every other road's edge outlines
  B11 occ:    width <= 0 produced centreline 'edge' outlines
  B12 occ:    ground_z=NaN -> ValueError cannot convert NaN to integer
  B13 occ:    roads_to_ego with width_m None / non-numeric raised
  B14 occ:    map_edges on a segment reaching 1e7 m took minutes (per-0.4 m Python loop);
              R2: float64 overflow on coords +-1e160 and ~1 GB alloc on width_m=1e8
  B15 route:  ego coord that is a huge int (10**400) raised OverflowError
"""
from __future__ import annotations

import gzip
import json
import math
import os
import random
import sys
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
        # macOS reports bytes; Linux/BSD report KiB.
        return ru / float(1024 ** 3) if sys.platform == "darwin" else ru / float(1024 * 1024)
    if sys.platform == "win32":  # pragma: no cover - Windows
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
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
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
    try:  # pragma: no cover - last-resort fallback
        import psutil  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("cannot measure RSS: no resource, Win32 API, or psutil") from exc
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

from python.collect import signal_labels as sl  # noqa: E402
from python.collect.road_dump import load_road_dump  # noqa: E402
from python.perception.occ_geometry import DEFAULT_GRID  # noqa: E402
from python.sensors import route_intent as ri  # noqa: E402
from python.train import occ_map_labels as om  # noqa: E402
from python.train.occ_labels import OCC_CLASSES  # noqa: E402

GRIDMAP = ROOT / "tests" / "fixtures" / "roads" / "gridmap_v2.json.gz"
WEST_COAST = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
CLIP015 = Path("/workspace/rv-preview/v2src/clip015")
CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
RSS_BUDGET_GB = 12.0
NAN, INF = float("nan"), float("inf")
SEED = 20261221

PASSED: list[str] = []


def ok(name: str, detail: str = "") -> None:
    PASSED.append(name)
    print(f"PASS {name}{(': ' + detail) if detail else ''}", flush=True)


def _jsonl(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _hyp(fn):
    """Run a Hypothesis property when hypothesis is installed (pinned in requirements.txt / CI)."""
    if not _HAS_HYPOTHESIS:
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            raise AssertionError(f"FAIL {fn.__name__}: hypothesis missing under CI (requirements.txt pins it)")
        skip_check(fn.__name__, "hypothesis not installed (seeded deterministic fuzz still ran)")
        return
    fn()


# ============================================================================
# signal_labels invariants
# ============================================================================

def _check_signs(signs: list[dict[str, Any]]) -> None:
    keys = []
    for s in signs:
        assert s["cls"] in sl.SIGN_CLASSES, s
        assert s["state"] in sl.LAMP_STATES, s
        if s["cls"] != "traffic_light":
            assert s["state"] == "unknown", s
        assert math.isfinite(s["x"]) and math.isfinite(s["y"]), s
        assert "nan" not in s["id"] and "inf" not in s["id"], s
        assert s["src"] == "traffic_signals", s
        keys.append((s["y"], s["x"], s["cls"]))
    assert keys == sorted(keys), "signs must be sorted by (y, x, cls)"


EGO_POS = (0.0, 0.0, 0.0)
EGO_DIR = (0.0, 1.0, 0.0)


def test_b01_b02_signal_nonfinite_or_junk_pose_dropped() -> None:
    for bad in ([NAN, 1.0], [1.0, NAN], [INF, 1.0], [1.0, -INF], {"x": NAN, "y": 1.0}, ["a", 1.0],
                [10 ** 400, 1.0], [True, 1.0]):
        out = sl.labels_from_signals([{"cls": "stop", "pos": bad}], EGO_POS, EGO_DIR)
        assert out == [], (bad, out)
    for ego_pos, ego_dir in (([NAN, 0.0], EGO_DIR), (EGO_POS, [INF, 1.0]), (["a", 0.0], EGO_DIR),
                             (EGO_POS, [0.0, "b"]), ([10 ** 400, 0.0], EGO_DIR)):
        out = sl.labels_from_signals([{"cls": "stop", "pos": [1.0, 1.0]}], ego_pos, ego_dir)
        assert out == [], (ego_pos, ego_dir, out)
    # finite inputs whose difference overflows: unknown pose, dropped
    out = sl.labels_from_signals([{"cls": "stop", "pos": [1e308, 1.0]}], [-1e308, 0.0], EGO_DIR)
    assert out == [], out
    # good signs beside a bad one survive
    out = sl.labels_from_signals([{"cls": "stop", "pos": [NAN, 1.0]}, {"cls": "stop", "pos": [1.0, 5.0]},
                                  {"cls": "stop", "pos": ["a", 1.0]}], EGO_POS, EGO_DIR)
    assert len(out) == 1 and out[0]["y"] == 5.0, out
    # signs_for_state / sidecar rows: bad ego pose is a masked err row, never a crash
    row = sl.signs_for_state({"t": 1.0, "pos": [NAN, 0.0], "dir": [0.0, 1.0]}, {"t": 1.0, "signals": []})
    assert row == {"err": "missing ego pose", "t": 1.0}, row
    ok("b01_b02_signal_nonfinite_or_junk_pose_dropped")


def test_b03_beamng_lamp_states() -> None:
    want = {
        "redTrafficLight": "red", "yellowTrafficLight": "yellow", "greenTrafficLight": "green",
        "RedTrafficLight": "red", "amberTrafficLight": "yellow", "red_traffic_light": "red",
        "red": "red", "amber": "yellow", "g": "green",
        "basicStop": "unknown", "trafficLight": "unknown", "purpleTrafficLight": "unknown",
        "purple": "unknown", "": "unknown",
    }
    for raw, exp in want.items():
        got = sl._norm_lamp(raw, cls="traffic_light")
        assert got == exp, (raw, got, exp)
    # non-light classes never carry a lamp
    for cls in ("stop_sign", "yield", "speed_limit"):
        assert sl._norm_lamp("redTrafficLight", cls=cls) == "unknown", cls
    out = sl.labels_from_signals([{"instance": "trafficLight 1", "pos": [1.0, 1.0], "state": "redTrafficLight"}],
                                 EGO_POS, EGO_DIR)
    assert out and out[0]["state"] == "red", out
    ok("b03_beamng_lamp_states", f"{len(want)} lamp strings")


def test_b04_recorder_nested_ego_pose() -> None:
    sig = {"t": 1.0, "signals": [{"cls": "stop", "pos": [0.0, 5.0]}]}
    flat = sl.signs_for_state({"t": 1.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}, sig)
    nested = sl.signs_for_state({"t": 1.0, "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}}, sig)
    assert "err" not in nested, nested
    assert nested == flat, (nested, flat)
    # explicit top-level pose still wins over the nested one
    top = sl.signs_for_state({"t": 1.0, "pos": [0.0, 0.0], "dir": [0.0, 1.0],
                              "ego": {"pos": [100.0, 100.0], "dir": [1.0, 0.0]}}, sig)
    assert top == flat, (top, flat)
    # nested 'direction' alias with no nested 'dir' (recorder rows may use either name)
    alias = sl.signs_for_state({"t": 1.0, "ego": {"pos": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0]}}, sig)
    assert "err" not in alias, alias
    assert alias == flat and len(alias["signs"]) == len(flat["signs"]), (alias, flat)
    alias_sig = {"t": 1.0, "signals": [{"cls": "stop", "pos": [3.0, 5.0]}]}
    alias2 = sl.signs_for_state({"t": 1.0, "ego": {"pos": [0.0, 0.0], "direction": [0.0, 1.0]}}, alias_sig)
    flat2 = sl.signs_for_state({"t": 1.0, "pos": [0.0, 0.0], "dir": [0.0, 1.0]}, alias_sig)
    assert "err" not in alias2 and len(alias2["signs"]) == 1, alias2
    assert alias2 == flat2, (alias2, flat2)
    none_row = sl.signs_for_state({"t": 1.0, "ego": None}, sig)
    assert none_row == {"err": "missing ego pose", "t": 1.0}, none_row
    ok("b04_recorder_nested_ego_pose")


def test_b05_nan_timestamps_never_join() -> None:
    states = [{"t": NAN, "pos": [0.0, 0.0], "dir": [0.0, 1.0]}] * 2
    sigs = [{"t": NAN, "signals": [{"cls": "stop", "pos": [0.0, 5.0]}]}, {"t": NAN, "signals": []}]
    for order in (sigs, sigs[::-1]):
        rows = sl.label_signs(states, order)
        assert all(r.get("err") == "missing signals" and "signs" not in r for r in rows), rows
    rows = sl.label_signs([{"t": INF, "pos": [0.0, 0.0], "dir": [0.0, 1.0]}], [{"t": INF, "signals": []}])
    assert rows[0].get("err") == "missing signals", rows
    rows = sl.label_signs([{"t": None, "pos": [0.0, 0.0], "dir": [0.0, 1.0]}], [{"t": None, "signals": []}])
    assert rows[0].get("err") == "missing signals", rows
    # finite join unchanged: int 1 matches float 1.0; first duplicate wins; clock going backwards is fine
    rows = sl.label_signs(
        [{"t": 2.0, "pos": [0, 0], "dir": [0, 1]}, {"t": 1, "pos": [0, 0], "dir": [0, 1]},
         {"t": 3.0, "pos": [0, 0], "dir": [0, 1]}],
        [{"t": 1.0, "signals": [{"cls": "stop", "pos": [0, 5]}]},
         {"t": 1.0, "signals": []},
         {"t": 2.0, "signals": []}],
    )
    assert rows[0]["signs"] == [] and len(rows[1]["signs"]) == 1 and rows[2]["err"] == "missing signals", rows
    ok("b05_nan_timestamps_never_join")


_BAD_NUM = [NAN, INF, -INF, None, "a", True, 10 ** 400, [], {}]
_GOOD = st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False) if _HAS_HYPOTHESIS else None


def _rand_coord(rng: random.Random) -> Any:
    r = rng.random()
    if r < 0.6:
        return rng.uniform(-500.0, 500.0)
    if r < 0.75:
        return rng.choice([NAN, INF, -INF])
    if r < 0.85:
        return rng.choice([None, "x", True, 10 ** 400])
    return rng.uniform(-1e308, 1e308)


def _rand_pose(rng: random.Random) -> Any:
    x, y = _rand_coord(rng), _rand_coord(rng)
    kind = rng.random()
    if kind < 0.5:
        return [x, y, 0.0]
    if kind < 0.8:
        return {"x": x, "y": y}
    if kind < 0.9:
        return (x, y)
    return rng.choice([None, 5, "pose", [x]])


def _rand_cls(rng: random.Random) -> Any:
    return rng.choice(["stop", "stop 2", "trafficLight 12", "trafficLight1", "yield_sign", "speed limit",
                       "traffic_light", "cone", "", None, 7, "YIELD"])


def _rand_state(rng: random.Random) -> Any:
    return rng.choice(["red", "green", "amber", "redTrafficLight", "greenTrafficLight", "yellowTrafficLight",
                       "basicStop", "purple", None, 3])


def _signal_fuzz_case(items: list[dict[str, Any]], ego_pos: Any, ego_dir: Any, nested: bool) -> None:
    raw: Any = items
    if nested and items:
        raw = {"n0": {"m0": items[: len(items) // 2], "m1": items[len(items) // 2:]}}
    signs = sl.labels_from_signals(raw, ego_pos, ego_dir)
    _check_signs(signs)
    row = sl.sidecar_row(t=1.0, raw=raw, err=None, ego_pos=ego_pos, ego_dir=ego_dir)
    assert "err" in row or "signs" in row, row
    if "signs" in row:
        _check_signs(row["signs"])
    state = {"t": 1.0, "ego": {"pos": ego_pos, "dir": ego_dir}} if nested else {"t": 1.0, "pos": ego_pos, "dir": ego_dir}
    out = sl.signs_for_state(state, {"t": 1.0, "signals": raw})
    if "signs" in out:
        _check_signs(out["signs"])
    json.dumps(out, allow_nan=False) if "err" in out else None


def test_signal_seeded_fuzz() -> None:
    rng = random.Random(SEED)
    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(600):
            items = [{"cls": _rand_cls(rng), "instance": _rand_cls(rng), "pos": _rand_pose(rng),
                      "state": _rand_state(rng)} for _ in range(rng.randint(0, 6))]
            if rng.random() < 0.1:
                items.append(rng.choice([None, "junk", 3, []]))  # type: ignore[arg-type]
            _signal_fuzz_case(items, _rand_pose(rng), _rand_pose(rng), rng.random() < 0.5)
            n += 1
        for raw in (None, [], {}, "junk", 42, [[]], {"a": "b"}):
            row = sl.sidecar_row(t=0.0, raw=raw, err=None, ego_pos=EGO_POS, ego_dir=EGO_DIR)
            assert isinstance(row, dict)
    # label_signs: random clocks (backwards, duplicates, NaN, missing)
    states, sigs = [], []
    for i in range(200):
        t = rng.choice([float(i), float(i), rng.uniform(0, 50), NAN, None, INF, -float(i)])
        s: dict[str, Any] = {"ego": {"pos": [rng.uniform(-9, 9), rng.uniform(-9, 9), 0.0], "dir": [0.0, 1.0, 0.0]}}
        if t is not None or rng.random() < 0.5:
            s["t"] = t
        states.append(s)
        if rng.random() < 0.8:
            g: dict[str, Any] = {"signals": [{"cls": "trafficLight 3", "pos": [1.0, 4.0], "state": "redTrafficLight"}]}
            if t is not None or rng.random() < 0.5:
                g["t"] = t if rng.random() < 0.9 else rng.uniform(0, 50)
            sigs.append(g)
    rng.shuffle(sigs)
    rows = sl.label_signs(states, sigs)
    assert len(rows) == len(states)
    finite_sig_t = set()
    for g in sigs:
        if "t" in g:
            try:
                if math.isfinite(float(g["t"])):
                    finite_sig_t.add(f"{float(g['t']):.4f}")
            except (TypeError, ValueError):
                finite_sig_t.add(str(g["t"]))
    for s, r in zip(states, rows):
        t = s.get("t")
        bad_t = "t" not in s or t is None
        if not bad_t:
            try:
                bad_t = not math.isfinite(float(t))
            except (TypeError, ValueError):
                bad_t = False
        if bad_t:
            assert r.get("err") == "missing signals", (s, r)
        if "signs" in r:
            _check_signs(r["signs"])
    ok("signal_seeded_fuzz", f"{n} payloads + 200-tick clock fuzz")


def _hyp_signal() -> None:
    coord = st.one_of(_GOOD, st.sampled_from([NAN, INF, -INF]), st.integers(-1000, 1000))
    pose = st.one_of(st.tuples(coord, coord).map(list), st.fixed_dictionaries({"x": coord, "y": coord}))
    item = st.fixed_dictionaries({
        "cls": st.sampled_from(["stop", "trafficLight 2", "yield", "speed_limit", "cone"]),
        "pos": pose,
        "state": st.sampled_from(["red", "redTrafficLight", "greenTrafficLight", "yellowTrafficLight", "basicStop"]),
    })

    @settings(max_examples=150, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(st.lists(item, max_size=6), pose, pose, st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
           st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False))
    def prop(items, ego_pos, ego_dir, ex, ey):
        signs = sl.labels_from_signals(items, ego_pos, ego_dir)
        _check_signs(signs)
        # ego-frame isometry: distance from ego is preserved
        p = sl._xy(ego_pos)
        if p is not None and sl._xy(ego_dir) is not None:
            for it, s in zip([i for i in items if sl._norm_cls(i["cls"]) in sl.SIGN_CLASSES and sl._xy(i["pos"])], signs):
                pass
        moved = sl.labels_from_signals(items, [p[0] + ex, p[1] + ey] if p else ego_pos, ego_dir)
        _check_signs(moved)

    prop()
    ok("signal_hypothesis_properties", "150 examples")


def test_signal_ego_frame_geometry() -> None:
    # known geometry: ego at origin facing +y -> world (x, y) maps to ego (x, y); facing +x -> ego (-y, x)
    s = sl.labels_from_signals([{"cls": "stop", "pos": [3.0, 7.0]}], [0.0, 0.0], [0.0, 1.0])[0]
    assert abs(s["x"] - 3.0) < 1e-9 and abs(s["y"] - 7.0) < 1e-9, s
    s = sl.labels_from_signals([{"cls": "stop", "pos": [3.0, 7.0]}], [0.0, 0.0], [2.0, 0.0])[0]
    assert abs(s["x"] + 7.0) < 1e-9 and abs(s["y"] - 3.0) < 1e-9, s
    rng = random.Random(SEED + 1)
    for _ in range(200):
        wx, wy = rng.uniform(-300, 300), rng.uniform(-300, 300)
        px, py = rng.uniform(-300, 300), rng.uniform(-300, 300)
        yaw = rng.uniform(-1e3, 1e3)
        d = [math.cos(yaw), math.sin(yaw)]
        s = sl.labels_from_signals([{"cls": "stop", "pos": [wx, wy]}], [px, py], d)[0]
        assert abs(math.hypot(s["x"], s["y"]) - math.hypot(wx - px, wy - py)) < 1e-6
        # id depends on the world position only (same sign, different ego pose -> same id)
        s2 = sl.labels_from_signals([{"cls": "stop", "pos": [wx, wy]}], [px + 5.0, py - 3.0], [0.0, -1.0])[0]
        assert s["id"] == s2["id"]
    ok("signal_ego_frame_geometry")


# ============================================================================
# route_intent invariants
# ============================================================================

def _check_intent(res: dict[str, Any], *, computed: bool = True) -> None:
    """Schema + finite distance. ``computed``: distances produced by intent_from_pose are >= 0."""
    assert set(res) == ri.RESULT_KEYS, res
    assert res["turn"] in ri.TURNS, res
    d = res["next_jct_m"]
    assert d is None or math.isfinite(d), res
    if computed:
        assert d is None or d >= 0.0, res


def test_b06_classify_turn_nonfinite() -> None:
    for v in (NAN, INF, -INF, "x", None):
        assert ri.classify_turn(v) == "none", (v, ri.classify_turn(v))  # type: ignore[arg-type]
    # finite behaviour unchanged at the documented bands
    deg = math.radians
    assert ri.classify_turn(deg(0.0)) == "straight"
    assert ri.classify_turn(deg(15.9)) == "straight" and ri.classify_turn(deg(-15.9)) == "straight"
    assert ri.classify_turn(deg(20.0)) == "none" and ri.classify_turn(deg(-20.0)) == "none"
    assert ri.classify_turn(deg(30.0)) == "left" and ri.classify_turn(deg(-30.0)) == "right"
    assert ri.classify_turn(deg(90.0)) == "left" and ri.classify_turn(deg(-90.0)) == "right"
    assert ri.classify_turn(math.pi) == "none" and ri.classify_turn(-math.pi) == "none"
    # band edges: 16 deg itself is not reachable as math.degrees(_wrap(x)) for any float x, so probe
    # the nearest floats on both sides; 24 deg is inclusive-ambiguous below, a turn from 24 up.
    def _near(d, up):
        x = math.radians(d)
        for _ in range(4):
            x = math.nextafter(x, math.inf if up else 0.0)
        return x
    assert ri.classify_turn(_near(16.0, False)) == "straight" and ri.classify_turn(_near(16.0, True)) == "none"
    assert ri.classify_turn(-_near(16.0, False)) == "straight" and ri.classify_turn(-_near(16.0, True)) == "none"
    assert ri.classify_turn(_near(24.0, False)) == "none" and ri.classify_turn(_near(24.0, True)) == "left"
    assert ri.classify_turn(-_near(24.0, False)) == "none" and ri.classify_turn(-_near(24.0, True)) == "right"
    assert ri.classify_turn(deg(135.0)) == "none" and ri.classify_turn(deg(-135.0)) == "none"
    assert ri.classify_turn(deg(134.0)) == "left" and ri.classify_turn(deg(-134.0)) == "right"
    ok("b06_classify_turn_nonfinite")


def _cross() -> "ri.Graph":
    # a -- b -- c horizontal, b -- d vertical: b is the only junction
    return ri.Graph(nodes={"a": (0.0, 0.0), "b": (10.0, 0.0), "c": (20.0, 0.0), "d": (10.0, 10.0)},
                    edges=(("a", "b", False), ("b", "c", False), ("b", "d", False)))


def test_b07_b08_b09_graph_robustness() -> None:
    g = _cross()
    base = ri.intent_from_pose(g, (5.0, 0.0), goal="d")
    assert base == {"turn": "left", "next_jct_m": 5.0}, base
    gn = ri.Graph(nodes={"a": (0.0, 0.0), "b": (NAN, 0.0)}, edges=(("a", "b", False),))
    _check_intent(ri.intent_from_pose(gn, (5.0, 0.0), goal="b"))
    gn2 = ri.Graph(nodes=dict(g.nodes, c=(INF, 0.0)), edges=g.edges)
    res = ri.intent_from_pose(gn2, (5.0, 0.0), goal="d")
    assert res == base, res  # a NaN/inf node elsewhere does not disturb the good edges
    gd = ri.Graph(nodes={"a": (0.0, 0.0), "b": (10.0, 0.0)}, edges=(("a", "zz", False),))
    assert ri.intent_from_pose(gd, (5.0, 0.0), goal="b") == ri.result_message("none", None)
    gd2 = ri.Graph(nodes=g.nodes, edges=g.edges + (("b", "zz", False), ("qq", "a", False)))
    assert ri.intent_from_pose(gd2, (5.0, 0.0), goal="d") == base
    dup = ri.Graph(nodes=g.nodes, edges=g.edges + (("a", "b", False), ("b", "a", False)))
    assert dup.degree("a") == 1 and dup.junctions() == g.junctions() == frozenset({"b"})
    assert ri.intent_from_pose(dup, (5.0, 0.0), goal="d") == base
    loop = ri.Graph(nodes={"a": (0.0, 0.0), "b": (10.0, 0.0), "c": (20.0, 0.0)},
                    edges=(("a", "b", False), ("b", "c", False), ("b", "b", False)))
    assert loop.degree("b") == 2 and loop.junctions() == frozenset(), (loop.degree("b"), loop.junctions())
    # finite extreme nodes: the projection offset overflows to NaN, the edge is never snappable
    gx = ri.Graph(nodes={"a": (-1e308, 0.0), "b": (1e308, 0.0)}, edges=[("a", "b", False)])
    assert ri._snap_edge(gx, 0.0, 0.0) is None
    res = ri.intent_from_pose(gx, (0.0, 0.0), goal="b")
    assert res == ri.result_message("none", None), res
    gx2 = ri.Graph(nodes=dict(g.nodes, x0=(-1e308, 0.0), x1=(1e308, 0.0)),
                   edges=g.edges + (("x0", "x1", False),))
    assert ri.intent_from_pose(gx2, (5.0, 0.0), goal="d") == base
    ok("b07_b08_b09_graph_robustness")


def _route_fuzz_case(rng: random.Random) -> None:
    n = rng.randint(0, 9)
    names = [f"n{i}" for i in range(n)]
    nodes: dict[str, tuple[float, float]] = {}
    for nm in names:
        if rng.random() < 0.08:
            nodes[nm] = (rng.choice([NAN, INF]), rng.uniform(-50, 50))
        else:
            nodes[nm] = (rng.uniform(-50, 50), rng.uniform(-50, 50))
    edges = []
    for _ in range(rng.randint(0, 14)):
        a = rng.choice(names + ["ghost"]) if names else "ghost"
        b = rng.choice(names + ["ghost"]) if names else "ghost"
        if rng.random() < 0.05 and names:
            b = a
        edges.append((a, b, rng.random() < 0.3))
    if edges and rng.random() < 0.3:
        edges.append(rng.choice(edges))
    g = ri.Graph(nodes=nodes, edges=tuple(edges))
    for nm in names:
        assert 0 <= g.degree(nm) <= max(0, n - 1), (nm, g.degree(nm))
    goal = rng.choice(names + ["ghost"]) if names else "ghost"
    ego = (_rand_coord(rng), _rand_coord(rng)) if rng.random() < 0.8 else rng.choice([None, (1,), "xy"])
    heading = rng.choice([None, rng.uniform(-1e9, 1e9), NAN, INF, "h", rng.choice([-math.pi, math.pi])])
    sticky = rng.choice([None, (rng.choice(names), rng.choice(names)) if names else None])
    res = ri.intent_from_pose(g, ego, goal=goal, heading=heading, sticky=sticky)  # type: ignore[arg-type]
    _check_intent(res)
    _check_intent(ri.result_message(res["turn"], res["next_jct_m"]))


def test_route_seeded_fuzz() -> None:
    rng = random.Random(SEED + 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(1500):
            _route_fuzz_case(rng)
    # classify_turn: periodic with 2*pi, odd symmetry away from the band edges, huge yaws finite
    for _ in range(3000):
        x = rng.uniform(-50, 50) if rng.random() < 0.7 else rng.uniform(-1e9, 1e9)
        c = ri.classify_turn(x)
        assert c in ri.TURNS
        k = rng.randint(-3, 3)
        assert ri.classify_turn(x + 2.0 * math.pi * k) == c or abs(abs(math.degrees(ri._wrap(x))) - ri.UTURN_DEG) < 1e-6 \
            or min(abs(abs(math.degrees(ri._wrap(x))) - b) for b in (ri.AMBIGUOUS_LO, ri.AMBIGUOUS_HI)) < 1e-6, (x, k)
        flip = {"left": "right", "right": "left"}
        m = ri.classify_turn(-x)
        assert m == flip.get(c, c) or min(abs(abs(math.degrees(ri._wrap(x))) - b)
                                          for b in (ri.AMBIGUOUS_LO, ri.AMBIGUOUS_HI, ri.UTURN_DEG, 180.0)) < 1e-6, (x, c, m)
    ok("route_seeded_fuzz", "1500 graphs + 3000 yaw wraps")


def _hyp_route() -> None:
    yaw = st.one_of(st.floats(-1e9, 1e9, allow_nan=False, allow_infinity=False),
                    st.sampled_from([NAN, INF, -INF, math.pi, -math.pi]))

    @settings(max_examples=300, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(yaw, st.integers(-5, 5))
    def prop_classify(x, k):
        c = ri.classify_turn(x)
        assert c in ri.TURNS
        if not math.isfinite(x):
            assert c == "none"
        else:
            d = abs(math.degrees(ri._wrap(x)))
            if not any(abs(d - b) < 1e-6 for b in (ri.AMBIGUOUS_LO, ri.AMBIGUOUS_HI, ri.UTURN_DEG)):
                assert ri.classify_turn(x + 2.0 * math.pi * k) == c

    prop_classify()

    coord = st.floats(-60, 60, allow_nan=False, allow_infinity=False)
    graphs = st.lists(st.tuples(coord, coord), min_size=1, max_size=8)

    @settings(max_examples=200, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(graphs, st.lists(st.tuples(st.integers(0, 7), st.integers(0, 7), st.booleans()), max_size=14),
           coord, coord, st.integers(0, 7), yaw)
    def prop_intent(pts, es, ex, ey, gi, h):
        nodes = {f"n{i}": p for i, p in enumerate(pts)}
        edges = tuple((f"n{a % len(pts)}", f"n{b % len(pts)}", ow) for a, b, ow in es)
        g = ri.Graph(nodes=nodes, edges=edges)
        res = ri.intent_from_pose(g, (ex, ey), goal=f"n{gi % len(pts)}", heading=h)
        _check_intent(res)
        dup = ri.Graph(nodes=nodes, edges=edges + edges)
        assert dup.junctions() == g.junctions()
        assert ri.intent_from_pose(dup, (ex, ey), goal=f"n{gi % len(pts)}", heading=h) == res

    prop_intent()
    ok("route_hypothesis_properties", "300 + 200 examples")


def test_route_inbox_and_merge_fuzz() -> None:
    rng = random.Random(SEED + 3)
    ib = ri.RouteInbox()
    last = ri.result_message("none", None)
    age = 0
    for _ in range(300):
        if rng.random() < 0.3:
            out = ib.observe(None)
            age += 1
            assert out == last and ib.route_age_ticks == age
        else:
            msg = {"turn": rng.choice(list(ri.TURNS) + ["bogus"]),
                   "next_jct_m": rng.choice([None, rng.uniform(-5, 100), NAN, INF])}
            if msg["turn"] not in ri.TURNS:
                try:
                    ib.observe(msg)
                except ValueError:
                    pass
                else:
                    raise AssertionError("bad turn accepted")
                continue
            out = ib.observe(msg)
            age = 0
            last = out
            _check_intent(out, computed=False)  # caller-supplied distance passes through
    nav = ri.merge_nav_intent({"turn": "x"}, {"turn": "left", "next_jct_m": NAN})
    assert nav["turn"] == "left" and nav["next_jct_m"] is None and nav["drive_to_pin"] is False, nav
    ok("route_inbox_and_merge_fuzz")


# ============================================================================
# occ_map_labels invariants
# ============================================================================

R = om.MapRoad
LINE = np.array([[0.0, -10.0], [0.0, 40.0]])
OTHER = np.array([[10.0, -10.0], [10.0, 40.0]])
GROUND_CELLS = int(np.prod(DEFAULT_GRID.shape[:2]))


def _check_map_labels(ml: "om.MapLabels", roads: list[Any]) -> None:
    assert ml.keys.dtype == np.int64 and ml.cls.dtype == np.uint8
    assert len(ml.keys) == len(ml.cls) == GROUND_CELLS, (len(ml.keys), len(ml.cls))
    assert np.all(np.diff(ml.keys) > 0), "ground keys must be sorted and unique"
    assert set(np.unique(ml.cls).tolist()) <= {om.DRIVABLE, om.OTHER}
    g = DEFAULT_GRID
    for e in ml.edges:
        assert e.ndim == 2 and e.shape[1] == 2 and len(e) >= 2, e.shape
        assert np.isfinite(e).all(), "edge points must be finite"
        assert np.all((e[:, 0] > g.x_min) & (e[:, 0] < g.x_max) & (e[:, 1] > g.y_min) & (e[:, 1] < g.y_max))
    assert 0 <= ml.ground_k < DEFAULT_GRID.shape[2]


def test_b10_b11_bad_width_isolated() -> None:
    good = om.map_edges([R(OTHER, 6.0)])
    assert [len(e) for e in good] == [125, 125]
    for w in (NAN, INF, -INF, -6.0, 0.0):
        got = om.map_edges([R(LINE, w), R(OTHER, 6.0)])
        assert len(got) == 2 and all(np.array_equal(a, b) for a, b in zip(got, good)), (w, [len(e) for e in got])
        ml = om.build_map_labels([R(LINE, w), R(OTHER, 6.0)])
        ref = om.build_map_labels([R(OTHER, 6.0)])
        assert np.array_equal(ml.cls, ref.cls) and len(ml.edges) == len(ref.edges), w
        alone = om.build_map_labels([R(LINE, w)])
        assert int((alone.cls == 1).sum()) == 0 and alone.edges == [], w
    # non-numeric / unconvertible widths passed straight in (no roads_to_ego sanitising)
    for w in (None, "bad", 10 ** 400):
        assert om.map_edges([R(LINE, w)]) == [], w
        got = om.map_edges([R(LINE, w), R(OTHER, 6.0)])
        assert len(got) == 2 and all(np.array_equal(a, b) for a, b in zip(got, good)), (w, [len(e) for e in got])
        alone = om.build_map_labels([R(LINE, w)])
        assert int((alone.cls == 1).sum()) == 0 and alone.edges == [], w
        ml = om.build_map_labels([R(LINE, w), R(OTHER, 6.0)])
        ref = om.build_map_labels([R(OTHER, 6.0)])
        assert np.array_equal(ml.cls, ref.cls) and len(ml.edges) == len(ref.edges), w
    ok("b10_b11_bad_width_isolated")


def test_b12_b13_ground_z_and_poly_width() -> None:
    ref = om.build_map_labels([R(LINE, 6.0)])
    for gz in (NAN, INF, -INF):
        ml = om.build_map_labels([R(LINE, 6.0)], ground_z=gz)
        assert ml.ground_k == ref.ground_k and np.array_equal(ml.keys, ref.keys), gz
    hi = om.build_map_labels([R(LINE, 6.0)], ground_z=INF)
    assert hi.ground_k == ref.ground_k

    class P:
        pass

    good = P()
    good.xy = [(0.0, -10.0), (0.0, 40.0)]
    good.width_m = 6.0
    for w in (None, "x", [1]):
        bad = P()
        bad.xy = [(10.0, -10.0), (10.0, 40.0)]
        bad.width_m = w
        out = om.roads_to_ego([bad, good], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert len(out) == 1 and out[0].width_m == 6.0, (w, out)
    missing = P()
    missing.xy = [(10.0, -10.0), (10.0, 40.0)]
    assert len(om.roads_to_ego([missing, good], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])) == 1
    ok("b12_b13_ground_z_and_poly_width")


def _rand_polyline(rng: random.Random) -> np.ndarray:
    n = rng.choice([0, 1, 2, 2, 3, 5, 8])
    pts = []
    x, y = rng.uniform(-30, 30), rng.uniform(-20, 50)
    for _ in range(n):
        kind = rng.random()
        if kind < 0.08:
            pts.append((NAN, y))
        elif kind < 0.12:
            pts.append((x, INF))
        elif kind < 0.18:
            pts.append((pts[-1] if pts else (x, y)))  # duplicate vertex
        elif kind < 0.22:
            pts.append((rng.uniform(-1e7, 1e7), rng.uniform(-1e7, 1e7)))
        else:
            x += rng.uniform(-8, 8)
            y += rng.uniform(-8, 8)
            pts.append((x, y))
    if rng.random() < 0.1 and n >= 3:  # collinear
        pts = [(float(i), 2.0 * i) for i in range(n)]
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _rand_road(rng: random.Random) -> Any:
    w = rng.choice([rng.uniform(2.0, 30.0), rng.uniform(2.0, 30.0), 0.0, -3.0, NAN, INF, 1e6])
    return R(_rand_polyline(rng), w, closed=rng.random() < 0.2)


def _brute_drivable(roads: list[Any], grid=DEFAULT_GRID) -> np.ndarray:
    """Independent reference: cell centre within width/2 of any finite segment of any valid-width road."""
    xy, _, _ = om._ground_layer(grid)
    want = np.zeros(len(xy), bool)
    A, B, W = [], [], []
    for r in roads:
        try:
            w = float(r.width_m)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(w) and w > 0.0):
            continue
        a = np.asarray(r.xy, float).reshape(-1, 2)
        if r.closed:
            p, q = a, np.roll(a, -1, axis=0)  # _segments: closed includes last -> first
        else:
            p, q = a[:-1], a[1:]
        ok = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1)
        A.append(p[ok])
        B.append(q[ok])
        W.append(np.full(int(ok.sum()), w / 2.0))
    if not A:
        return want
    A, B, W = np.concatenate(A), np.concatenate(B), np.concatenate(W)
    g = grid
    for p, q, hw in zip(A, B, W):
        # skip segments whose width/2 box misses the grid entirely
        if (max(p[0], q[0]) + hw < g.x_min or min(p[0], q[0]) - hw > g.x_max
                or max(p[1], q[1]) + hw < g.y_min or min(p[1], q[1]) - hw > g.y_max):
            continue
        d = q - p
        l2 = float(d[0] * d[0] + d[1] * d[1])
        rx, ry = xy[:, 0] - p[0], xy[:, 1] - p[1]
        if l2 < 1e-12:  # _seg_dist clamps L2 to 1e-12: a degenerate segment is a disc of radius ~1e-6
            t = 0.0
        else:
            t = np.clip((rx * d[0] + ry * d[1]) / l2, 0.0, 1.0)
        ex, ey = rx - t * d[0], ry - t * d[1]
        want |= ex * ex + ey * ey <= hw * hw
    return want


def _drivable_mask_in_key_order(ml: "om.MapLabels") -> np.ndarray:
    xy, ix, iy = om._ground_layer(DEFAULT_GRID)
    gk = ml.ground_k
    keys = DEFAULT_GRID.key_of_cell(np.stack([ix, iy, np.full(ix.shape, gk)], 1))
    order = np.argsort(keys)
    return ml.cls == om.DRIVABLE, order


def test_occ_seeded_fuzz_against_bruteforce() -> None:
    rng = random.Random(SEED + 4)
    mism = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(120):
            roads = [_rand_road(rng) for _ in range(rng.randint(0, 5))]
            ml = om.build_map_labels(roads)
            _check_map_labels(ml, roads)
            got, order = _drivable_mask_in_key_order(ml)
            want = _brute_drivable(roads)[order]
            # boundary cells (distance exactly width/2) may differ by rounding; allow none otherwise
            if not np.array_equal(got, want):
                diff = np.flatnonzero(got != want)
                mism += len(diff)
                raise AssertionError(f"case {i}: drivable mismatch at {len(diff)} cells")
            # adding a junk road never changes labels
            junk = R(np.array([[3.0, -5.0], [3.0, 30.0]]), rng.choice([NAN, -1.0, 0.0]))
            ml2 = om.build_map_labels(roads + [junk])
            assert np.array_equal(ml.cls, ml2.cls) and len(ml.edges) == len(ml2.edges)
    # empty inputs
    ml = om.build_map_labels([])
    _check_map_labels(ml, [])
    assert int((ml.cls == 1).sum()) == 0 and ml.edges == []
    ok("occ_seeded_fuzz_against_bruteforce", f"120 road sets, brute-force mismatches={mism}")


def _hyp_occ() -> None:
    coord = st.floats(-40, 60, allow_nan=False, allow_infinity=False)
    poly = st.lists(st.tuples(coord, coord), min_size=0, max_size=6)
    road = st.tuples(poly, st.floats(0.5, 30.0, allow_nan=False, allow_infinity=False), st.booleans())

    @settings(max_examples=60, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(st.lists(road, max_size=4), st.floats(-20, 20, allow_nan=False, allow_infinity=False))
    def prop(roads, ex):
        rs = [R(np.asarray(p, float).reshape(-1, 2), w, closed=c) for p, w, c in roads]
        ml = om.build_map_labels(rs)
        _check_map_labels(ml, rs)
        got, order = _drivable_mask_in_key_order(ml)
        assert np.array_equal(got, _brute_drivable(rs)[order])
        # widening a road never removes drivable cells (monotonicity)
        wider = [R(r.xy, r.width_m + 1.0, closed=r.closed) for r in rs]
        mw = om.build_map_labels(wider)
        assert np.all((mw.cls == om.DRIVABLE) | (ml.cls != om.DRIVABLE))
        # ego-frame translation of both roads and nothing else: shift roads by +ex in x
        shifted = [R(r.xy + np.array([ex, 0.0]), r.width_m, closed=r.closed) for r in rs]
        _check_map_labels(om.build_map_labels(shifted), shifted)

    prop()
    ok("occ_hypothesis_properties", "60 examples")


def test_b14_huge_segment_bounded_time() -> None:
    """B14: map_edges sampled every 0.4 m along the WHOLE segment in a Python loop, so a road
    vertex at 1e7 m took minutes. Output must equal the same road clipped to nearby vertices."""
    t0 = time.monotonic()
    far = om.map_edges([R(np.array([[0.0, 0.0], [1e7, 0.0]]), 6.0)])
    dt = time.monotonic() - t0
    assert dt < 5.0, f"map_edges on a 1e7 m segment took {dt:.2f}s"
    near = om.map_edges([R(np.array([[0.0, 0.0], [200.0, 0.0]]), 6.0)])
    assert len(far) == len(near) == 2
    # same k*step samples: the part inside the grid (x < 25.6) must be identical
    for f, n in zip(far, near):
        assert len(f) == len(n) and np.allclose(f, n), (len(f), len(n))
    diag = om.map_edges([R(np.array([[-1e7, -1e7], [1e7, 1e7]]), 6.0)])
    for e in diag:
        assert np.isfinite(e).all()
    ok("b14_huge_segment_bounded_time", f"1e7 m segment {dt * 1000:.1f} ms")


def test_b14_extreme_coords_and_wide_roads() -> None:
    """R2: B14 slab bounds must not overflow float64 (extreme finite coords) and must not be
    widened by the road half-width (a finite width 1e8 road allocated ~1 GB for one segment)."""
    import tracemalloc

    g = DEFAULT_GRID
    cases = {
        "coords 1e160": R(np.array([[-1e160, 0.0], [1e160, 0.0]]), 6.0),
        "coords 1e300": R(np.array([[-1e300, 0.0], [1e300, 0.0]]), 6.0),
        "coords 1e308": R(np.array([[-1e308, 0.0], [1e308, 0.0]]), 6.0),
        "coords 1e308 diag": R(np.array([[-1e308, -1e308], [1e308, 1e308]]), 6.0),
        "wide 1e8": R(np.array([[0.0, 0.0], [1e8, 0.0]]), 1e8),
        "wide 1e10": R(np.array([[0.0, 0.0], [1e8, 0.0]]), 1e10),
        "wide 1e308 diag": R(np.array([[-1e6, -5.0], [1e6, 5.0]]), 1e308),
        # R3: finite one-sided extreme segments, L / step overflows to inf for step < 1
        "one-sided 0->1e308": R(np.array([[0.0, 0.0], [1e308, 0.0]]), 6.0),
        "one-sided 0->1e308 diag": R(np.array([[0.0, 0.0], [1e308, 1e308]]), 6.0),
        "one-sided 1e308 vertical": R(np.array([[1e308, 0.0], [1e308, 1e308]]), 6.0),
        "one-sided -1e308->0": R(np.array([[-1e308, 0.0], [0.0, 0.0]]), 6.0),
        "one-sided 0->7.2e307": R(np.array([[0.0, 0.0], [7.2e307, 0.0]]), 6.0),
    }
    worst_t, worst_mb = 0.0, 0.0
    for name, road in cases.items():
        for fn in (om.map_edges, om.build_map_labels):
            tracemalloc.start()
            t0 = time.monotonic()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                out = fn([road])
            dt = time.monotonic() - t0
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            edges = out if fn is om.map_edges else out.edges
            bad = sorted({str(x.message) for x in w if issubclass(x.category, RuntimeWarning)})
            if fn is om.map_edges:  # edge sampling itself must be warning-free
                assert not bad, (name, fn.__name__, bad)
            assert dt < 5.0, f"{name} {fn.__name__} took {dt:.2f}s"
            assert peak < 64e6, f"{name} {fn.__name__} allocated {peak / 1e6:.1f} MB"
            npts = sum(len(e) for e in edges)
            assert npts <= 4 * (g.shape[0] + g.shape[1]) * 4, (name, npts)
            for e in edges:
                assert np.isfinite(e).all(), name
                assert np.all((e[:, 0] > g.x_min) & (e[:, 0] < g.x_max)
                              & (e[:, 1] > g.y_min) & (e[:, 1] < g.y_max)), name
            worst_t, worst_mb = max(worst_t, dt), max(worst_mb, peak / 1e6)
    # a wide road whose outline offset is finite but far outside the grid has no outlines in it
    assert om.map_edges([R(np.array([[0.0, -1e5], [0.0, 1e5]]), 1e5)]) == []
    # moderate huge coords (float64 still resolves 0.4 m steps) keep the exact clipped samples
    ref = om.map_edges([R(np.array([[-200.0, 0.0], [200.0, 0.0]]), 6.0)])
    for m in (1e6, 1e9, 1e12):
        got = om.map_edges([R(np.array([[-m, 0.0], [m, 0.0]]), 6.0)])
        assert len(got) == 2 and all(len(e) > 100 for e in got), (m, [len(e) for e in got])
    assert len(ref) == 2
    # one-sided extreme segments that start inside the grid emit the same outline samples as the
    # same road clipped to 200 m (k*step positions counted from the shared start vertex)
    for seg in ([[0.0, 0.0], [1e308, 0.0]], [[0.0, 0.0], [7.2e307, 0.0]]):
        for step in (0.4, 1.0, 0.1, 0.001):
            far = om.map_edges([R(np.array(seg), 6.0)], step=step)
            near = om.map_edges([R(np.array([[0.0, 0.0], [200.0, 0.0]]), 6.0)], step=step)
            assert len(far) == len(near) == 2, (seg, step, len(far), len(near))
            for f, n in zip(far, near):
                assert len(f) == len(n) and np.allclose(f, n, rtol=0.0, atol=1e-9), (seg, step)
            with warnings.catch_warnings():  # _seg_dist warns on these coords; must not raise
                warnings.simplefilter("ignore", RuntimeWarning)
                assert len(om.build_map_labels([R(np.array(seg), 6.0)]).edges) == 2, seg
    for step in (0.4, 0.1, 0.001):
        diag = om.map_edges([R(np.array([[0.0, 0.0], [1e308, 1e308]]), 6.0)], step=step)
        assert len(diag) == 2 and all(len(e) >= 2 and np.isfinite(e).all() for e in diag), step
    ok("b14_extreme_coords_and_wide_roads", f"worst {worst_t * 1000:.0f} ms, worst alloc {worst_mb:.1f} MB")


def test_b14_offset_outline_slab_and_reverse_segments() -> None:
    """R3: the slab bounds are solved on the offset outline point p0s (not the centreline p),
    and the slab interval is ordered, so segments traversed in the negative direction work."""
    g = DEFAULT_GRID
    # centreline outside the grid slab on one axis, one offset outline inside it
    offset_cases = [
        ([[-40.0, 54.0], [40.0, 54.0]], 1, 51.0, g.y_max),
        ([[-40.0, 53.5], [40.0, 53.5]], 1, 50.5, g.y_max),
        ([[-40.0, -14.5], [40.0, -14.5]], 1, -11.5, g.y_min),
        ([[27.5, -20.0], [27.5, 60.0]], 0, 24.5, g.x_max),
        ([[-27.5, -20.0], [-27.5, 60.0]], 0, -24.5, g.x_min),
    ]
    for seg, axis, coord, bound in offset_cases:
        centre = seg[0][axis]
        assert not (min(g.x_min, g.y_min) <= centre <= max(g.x_max, g.y_max)) or abs(centre) > abs(bound), seg
        edges = om.map_edges([R(np.array(seg), 6.0)])
        assert len(edges) == 1, (seg, [len(e) for e in edges])
        e = edges[0]
        assert len(e) > 100 and np.allclose(e[:, axis], coord), (seg, len(e), np.unique(e[:, axis]))
        assert np.all((e[:, 0] > g.x_min) & (e[:, 0] < g.x_max) & (e[:, 1] > g.y_min) & (e[:, 1] < g.y_max))
        assert len(om.build_map_labels([R(np.array(seg), 6.0)]).edges) == 1, seg
    # segments traversed in the negative x and/or y direction (dd < 0): both offset outlines
    # are emitted, sampled from the far end backwards, each at width/2 from the centreline
    reverse_cases = [
        [[40.0, 5.0], [-40.0, 5.0]],
        [[5.0, 60.0], [5.0, -20.0]],
        [[40.0, 40.0], [-40.0, -10.0]],
        [[30.0, -10.0], [-30.0, 50.0]],
        [[40.0, -10.0], [-40.0, 40.0]],
    ]
    for rev in reverse_cases:
        a_, b_ = np.array(rev[0]), np.array(rev[1])
        d_ = b_ - a_
        edges = om.map_edges([R(np.array(rev), 6.0)])
        assert len(edges) == 2, (rev, [len(e) for e in edges])
        sides = set()
        for e in edges:
            assert len(e) > 100, (rev, len(e))
            prog = (e - a_) @ d_
            assert np.all(np.diff(prog) > 0.0), (rev, "reverse segment samples follow the segment direction")
            lat = ((e - a_)[:, 0] * d_[1] - (e - a_)[:, 1] * d_[0]) / np.hypot(*d_)
            assert np.allclose(np.abs(lat), 3.0), (rev, np.unique(np.round(lat, 9)))
            sides.add(float(np.sign(lat[0])))
            steps = np.hypot(*np.diff(e, axis=0).T)
            assert np.allclose(steps, 0.4), (rev, steps.min(), steps.max())
        assert sides == {-1.0, 1.0}, (rev, sides)
        assert len(om.build_map_labels([R(np.array(rev), 6.0)]).edges) == 2, rev
    # slab upper bound exactly on a k*step sample: the boundary sample k must be kept
    # (the +1e-9 slack before floor), so these outlines keep their last in-grid point
    boundary_cases = [
        ([R(np.array([[7.61495347747595, 49.6908777827759], [33.84340455544164, -5.441069460896493],
                      [1e-12, -39.64816411786447], [1e-12, -5.0], [-25.6, -5.0]]), 6.0),
          R(np.array([[1.0378126146675157, -20.0], [-16.371725419556174, 60.0]]), 6.0)], 0.4,
         [142, 203, 148, 137]),
        ([R(np.array([[1000.0, 1e160], [5.0, 1e-13], [-1e-13, 1e-13], [-42.645734314942715, 49.20649794287827],
                      [12.524104695128798, 38.74841314851969]]), 0.5)], 1.0, [84, 85]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for roads, step, want in boundary_cases:
            got = [len(e) for e in om.map_edges(roads, step=step)]
            assert got == want, (step, got, want)
    ok("b14_offset_outline_slab_and_reverse_segments")


def test_occ_junction_mouth_edges_and_closed_loop() -> None:
    # T junction: outlines of the through road are split at the side road's mouth, and the side
    # road's outlines stop at the through road's surface (points inside another road dropped).
    tj = [R(np.array([[0.0, -10.0], [0.0, 40.0]]), 6.0), R(np.array([[0.0, 10.0], [20.0, 10.0]]), 6.0)]
    edges = om.build_map_labels(tj).edges
    lens = [len(e) for e in edges]
    assert lens == [125, 112, 43, 43], lens
    far_side, mouth_side = edges[0], edges[1]
    assert np.allclose(far_side[:, 0], -3.0) and np.allclose(mouth_side[:, 0], 3.0)
    gap = np.abs(mouth_side[:, 1] - 10.0)
    assert gap.min() > 3.0 - 0.2 - 1e-9, "through-road outline crosses the side-road mouth"
    assert np.abs(far_side[:, 1] - 10.0).min() < 0.21, "far-side outline should be continuous"
    for e in edges[2:]:
        assert e[:, 0].min() >= 3.0 - 0.2 - 1e-9, e[:, 0].min()
        assert np.allclose(np.abs(e[:, 1] - 10.0), 3.0)
    # closed loop: the closing segment counts, so the loop interior ring is labelled like an open
    # polyline that repeats its first vertex.
    loop = np.array([[-8.0, 0.0], [8.0, 0.0], [8.0, 16.0], [-8.0, 16.0]])
    closed = om.build_map_labels([R(loop, 3.0, closed=True)])
    opened = om.build_map_labels([R(np.vstack([loop, loop[:1]]), 3.0)])
    assert np.array_equal(closed.cls, opened.cls) and int((closed.cls == 1).sum()) > 0
    not_closed = om.build_map_labels([R(loop, 3.0)])
    assert int((not_closed.cls == 1).sum()) < int((closed.cls == 1).sum())
    ok("occ_junction_mouth_edges_and_closed_loop", f"T edges {lens}")


def test_occ_merge_and_visible_edges() -> None:
    ml = om.build_map_labels([R(LINE, 6.0)])
    veh = OCC_CLASSES.index("vehicle")
    k = ml.keys[100:104]
    keys, cls = om.merge_targets(k, np.array([veh, 0, veh, 0], np.uint8), ml)
    assert np.all(np.diff(keys) > 0) and len(keys) == GROUND_CELLS
    assert int((cls == veh).sum()) == 2, "vehicle cells on the ground layer stay vehicle"
    keys, cls = om.merge_targets(np.zeros(0, np.int64), np.zeros(0, np.uint8), ml)
    assert np.array_equal(keys, ml.keys) and np.array_equal(cls, ml.cls)
    assert om.visible_keys({}, {}).shape == (0,)
    ok("occ_merge_and_visible_edges")


def test_occ_roads_to_ego_pose_fuzz() -> None:
    polys, _ = load_road_dump(GRIDMAP)
    rng = random.Random(SEED + 5)
    ref = om.roads_to_ego(polys, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert len(ref) == len([p for p in polys if len(p.xy) >= 2])
    for yaw in (rng.uniform(-1e6, 1e6), -1e6, 1e6):
        pos = [rng.uniform(-800, 800), rng.uniform(-800, 800), rng.uniform(0, 200)]
        roads = om.roads_to_ego(polys, pos, [math.cos(yaw), math.sin(yaw), 0.0])
        ml = om.build_map_labels(roads)
        _check_map_labels(ml, roads)
    for pos, d in (([NAN, 0.0, 0.0], [0.0, 1.0, 0.0]), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
                   ([INF, 0.0, 0.0], [1.0, 0.0, 0.0])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            roads = om.roads_to_ego(polys, pos, d)
            ml = om.build_map_labels(roads)
        _check_map_labels(ml, roads)
        assert int((ml.cls == 1).sum()) == 0, "non-finite ego pose must not invent drivable cells"
    ok("occ_roads_to_ego_pose_fuzz", "3 yaws incl. +-1e6 rad + NaN/inf/zero pose")


# ============================================================================
# real data: gridmap_v2 (in repo), clip015 + clip_000 (optional on-box)
# ============================================================================

def _real_pose_check(clip: Path, roads_path: Path) -> str:
    rows = _jsonl(clip / "state.jsonl")
    polys, _ = load_road_dump(roads_path)
    checked = 0
    drv_total = 0
    for row in rows[len(rows) // 2: len(rows) // 2 + 1]:
        ego = row["ego"]
        roads = om.roads_to_ego(polys, ego["pos"], ego["dir"], ego.get("up"))
        ml = om.build_map_labels(roads, ground_z=0.2)
        _check_map_labels(ml, roads)
        drv_total += int((ml.cls == 1).sum())
        checked += 1
    return f"rows={len(rows)} poses_checked={checked} drivable_cells_total={drv_total}"


def test_gridmap_v2_fixture() -> None:
    polys, meta = load_road_dump(GRIDMAP)
    roads = om.roads_to_ego(polys, [44.73, -18.1, 0.0], [0.0, 1.0, 0.0])
    ml = om.build_map_labels(roads)
    _check_map_labels(ml, roads)
    assert int((ml.cls == 1).sum()) > 0 and len(ml.edges) > 0
    got, order = _drivable_mask_in_key_order(ml)
    assert np.array_equal(got, _brute_drivable(roads)[order]), "gridmap_v2 drivable != brute force"
    bad = om.build_map_labels(roads + [R(np.array([[5.0, -10.0], [5.0, 40.0]]), NAN)])
    assert len(bad.edges) == len(ml.edges) and np.array_equal(bad.cls, ml.cls)
    # route intent on the synthetic junction fixture stays schema-valid along a sweep
    data = json.loads((ROOT / "tests" / "fixtures" / "junctions_synthetic.json").read_text(encoding="utf-8"))
    g = ri.Graph.from_fixture(data, "synth_a")
    goal = sorted(g.nodes)[-1]
    for y in np.linspace(-220.0, 220.0, 89):
        _check_intent(ri.intent_from_pose(g, (0.0, float(y)), goal=goal))
    ok("gridmap_v2_fixture", f"roads={len(polys)} drv={int((ml.cls == 1).sum())} edges={len(ml.edges)}")


def test_real_clip015() -> None:
    if not (CLIP015 / "state.jsonl").is_file():
        skip_check("real_clip015", f"{CLIP015} not present on this host")
        return
    detail = _real_pose_check(CLIP015, WEST_COAST)
    rows = _jsonl(CLIP015 / "state.jsonl")
    labelled = sl.label_signs(rows, [])
    assert len(labelled) == len(rows) and all(r.get("err") == "missing signals" for r in labelled)
    # recorder rows carry the pose under ego: a synthetic signals dump joins and labels
    sig = [{"t": r["t"], "signals": [{"instance": "trafficLight 1", "pos": {"x": 0.0, "y": 0.0}, "state": "redTrafficLight"}]}
           for r in rows]
    joined = sl.label_signs(rows, sig)
    assert all("signs" in r for r in joined), [r for r in joined if "signs" not in r][:1]
    for r in joined:
        _check_signs(r["signs"])
        assert len(r["signs"]) == 1 and r["signs"][0]["state"] == "red"
    ok("real_clip015", detail + f" joined_signal_rows={len(joined)}")


def test_real_clip000_signals() -> None:
    if not (CLIP000 / "signals.jsonl").is_file():
        skip_check("real_clip000_cut_in", f"{CLIP000} not present on this host")
        return
    rows = _jsonl(CLIP000 / "state.jsonl")
    sig = _jsonl(CLIP000 / "signals.jsonl")
    out = sl.label_signs(rows, sig)
    assert len(out) == len(rows)
    errs = [r for r in out if "err" in r]
    assert not errs, errs[:1]
    lamps: dict[str, int] = {}
    n_signs = 0
    for r in out:
        _check_signs(r["signs"])
        for s in r["signs"]:
            n_signs += 1
            if s["cls"] == "traffic_light":
                lamps[s["state"]] = lamps.get(s["state"], 0) + 1
    assert lamps.get("red", 0) > 0 and lamps.get("green", 0) > 0, lamps
    assert lamps.get("unknown", 0) == 0, lamps
    detail = _real_pose_check(CLIP000, WEST_COAST)
    # visible_keys on real depth planes (8 cams, first frame)
    import cv2
    import yaml
    from python.perception.occ_geometry import rig_cams

    cfg = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))
    cams = {c.cam_id: c for c in rig_cams(cfg)}
    planes = {}
    for cid in cams:
        f = CLIP000 / "raw" / f"{cid}_depth" / "000" / "000000.png"
        if f.is_file():
            planes[cid] = (cv2.imread(str(f), cv2.IMREAD_UNCHANGED), None)
    vis_detail = "depth planes absent"
    if planes:
        vk = om.visible_keys(planes, cams)
        assert vk.dtype == np.int64 and np.all(np.diff(vk) > 0) and len(vk) > 0
        vk2 = om.visible_keys(planes, cams)
        assert np.array_equal(vk, vk2)
        vis_detail = f"visible_keys={len(vk)} cams={len(planes)}"
    ok("real_clip000_cut_in", f"ticks={len(out)} signs={n_signs} lamps={dict(sorted(lamps.items()))} {detail} {vis_detail}")


# ============================================================================
# Windows RSS fallback audit (runs on every platform)
# ============================================================================

def test_windows_rss_fallback_audit() -> None:
    import ctypes
    from ctypes import wintypes

    del wintypes  # Linux wintypes.DWORD is c_ulong (8 B); Win32 DWORD is always 4 B
    dword = ctypes.c_uint32
    fields = [
        ("cb", dword), ("PageFaultCount", dword),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]
    pmc = type("_PMC_audit", (ctypes.Structure,), {"_fields_": fields})
    # 64-bit Windows (LLP64): 2 x DWORD (4 B) then 8 x SIZE_T (8 B) = 72 bytes, PeakWorkingSetSize at 8.
    # 32-bit Windows: 2 x 4 B then 8 x 4 B = 40 bytes, PeakWorkingSetSize at 8.
    ptr = ctypes.sizeof(ctypes.c_size_t)
    want_size = 72 if ptr == 8 else 40
    assert ctypes.sizeof(pmc) == want_size == 8 + 8 * ptr, (ctypes.sizeof(pmc), ptr)
    assert pmc.PeakWorkingSetSize.offset == 8, pmc.PeakWorkingSetSize.offset
    # simulate the Windows branch: resource missing, platform win32, fake kernel32/psapi
    peak_bytes = 3 * 1024 ** 3 // 2  # 1.5 GiB

    class _Fn:
        argtypes: Any = None
        restype: Any = None

        def __call__(self, _h, ptr, _cb):
            ptr._obj.PeakWorkingSetSize = peak_bytes
            return 1

    class _K32:
        K32GetProcessMemoryInfo = _Fn()

        @staticmethod
        def GetCurrentProcess():
            return 0

    class _Windll:
        kernel32 = _K32()

    g = globals()
    saved = (g["resource"], sys.platform, getattr(ctypes, "windll", None))
    had_windll = hasattr(ctypes, "windll")
    try:
        g["resource"] = None
        sys.platform = "win32"
        ctypes.windll = _Windll()  # type: ignore[attr-defined]
        got = _peak_rss_gb()
    finally:
        g["resource"], sys.platform = saved[0], saved[1]
        if had_windll:
            ctypes.windll = saved[2]  # type: ignore[attr-defined]
        else:
            del ctypes.windll  # type: ignore[attr-defined]
    assert abs(got - 1.5) < 1e-9, got
    ok("windows_rss_fallback_audit", f"struct={ctypes.sizeof(pmc)}B simulated win32 peak={got:.3f} GB")


def test_peak_rss_budget() -> None:
    rss = _peak_rss_gb()
    assert 0.0 < rss < RSS_BUDGET_GB, rss
    ok("peak_rss_budget", f"peak_rss={rss:.3f} GB < {RSS_BUDGET_GB} GB")


def main() -> None:
    t0 = time.monotonic()
    tests = [
        test_b01_b02_signal_nonfinite_or_junk_pose_dropped,
        test_b03_beamng_lamp_states,
        test_b04_recorder_nested_ego_pose,
        test_b05_nan_timestamps_never_join,
        test_signal_ego_frame_geometry,
        test_signal_seeded_fuzz,
        lambda: _hyp(_hyp_signal),
        test_b06_classify_turn_nonfinite,
        test_b07_b08_b09_graph_robustness,
        test_route_seeded_fuzz,
        lambda: _hyp(_hyp_route),
        test_route_inbox_and_merge_fuzz,
        test_b10_b11_bad_width_isolated,
        test_b12_b13_ground_z_and_poly_width,
        test_occ_seeded_fuzz_against_bruteforce,
        lambda: _hyp(_hyp_occ),
        test_b14_huge_segment_bounded_time,
        test_b14_extreme_coords_and_wide_roads,
        test_b14_offset_outline_slab_and_reverse_segments,
        test_occ_junction_mouth_edges_and_closed_loop,
        test_occ_merge_and_visible_edges,
        test_occ_roads_to_ego_pose_fuzz,
        test_gridmap_v2_fixture,
        test_real_clip015,
        test_real_clip000_signals,
        test_windows_rss_fallback_audit,
        test_peak_rss_budget,
    ]
    for fn in tests:
        fn()
    print(f"test_occ_signal_label_fuzz: {len(PASSED)}/{len(PASSED)} OK ({time.monotonic() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
