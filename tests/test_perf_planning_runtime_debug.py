"""Perf: gt_geom grid-bag lookups must equal the full scan, bit for bit.

`project_road`, `_acquire` and `_successor` now look only at the roads in
the query's grid cell and fall back to the full scan when the cell result is
not provably the global one. The reference is the same module with
`_grid_bag` forced to return None, which takes the original full-scan path.
No timing assertions here.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.collect.road_loader import polys_from_network  # noqa: E402
from python.debug import gt_geom as G  # noqa: E402

MAPS = ("west_coast_usa", "east_coast_usa", "gridmap_v2", "small_island")


def _roads(name: str) -> list:
    with gzip.open(ROOT / "tests" / "fixtures" / "roads" / f"{name}.json.gz") as fh:
        spec = json.load(fh)
    return polys_from_network(spec["road_network"])


def _rep(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_rep(v) for v in value)
    if dataclasses.is_dataclass(value):
        return tuple((f.name, _rep(getattr(value, f.name))) for f in dataclasses.fields(value))
    if isinstance(value, float):
        return value.hex()  # bit-exact, and NaN == NaN
    return value


def _call(fn, *args, **kwargs):
    try:
        return ("ok", _rep(fn(*args, **kwargs)))
    except Exception as exc:  # noqa: BLE001  same exception type is part of the contract
        return ("exc", type(exc).__name__)


class _FullScan:
    """Force the original full-scan path by disabling the grid bag."""

    def __enter__(self):
        self._orig = G._grid_bag
        G._grid_bag = lambda roads, x, y: None
        return self

    def __exit__(self, *exc):
        G._grid_bag = self._orig
        return False


def _queries(roads: list, n: int, seed: int) -> list[tuple[float, float, float | None]]:
    rng = random.Random(seed)
    pts = [p for r in roads for p in r.xy]
    out: list[tuple[float, float, float | None]] = []
    for k in range(n):
        px, py = rng.choice(pts)
        spread = (2.0, 12.0, 25.0, 60.0, 500.0)[k % 5]
        x = px + rng.uniform(-spread, spread)
        y = py + rng.uniform(-spread, spread)
        h = None if k % 6 == 0 else rng.uniform(-math.pi, math.pi)
        out.append((x, y, h))
    return out


@pytest.mark.parametrize("name", MAPS)
def test_project_road_and_acquire_match_full_scan(name: str) -> None:
    roads = _roads(name)
    assert len(roads) > 10
    queries = _queries(roads, 120, seed=11)
    fast = [(_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h)) for x, y, h in queries]
    with _FullScan():
        slow = [(_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h)) for x, y, h in queries]
    assert fast == slow


@pytest.mark.parametrize("name", MAPS[:3])
def test_follow_and_label_match_full_scan(name: str) -> None:
    roads = _roads(name)
    queries = _queries(roads, 160, seed=5)

    def drive() -> list:
        follow = G.RoadFollow()
        label = G.RoadFollow()
        out = []
        for k, (x, y, h) in enumerate(queries):
            spd = (0.0, 6.0, 14.0)[k % 3]
            hit = G.project_follow(roads, x, y, h, follow, spd)
            out.append((_rep(hit), follow.road_id))
            out.append((_rep(G.follow_label(roads, x, y, h, label, spd)), label.road_id))
        return out

    fast = drive()
    with _FullScan():
        slow = drive()
    assert fast == slow


@pytest.mark.parametrize("name", MAPS)
def test_successor_matches_full_scan(name: str) -> None:
    roads = _roads(name)
    step = max(1, len(roads) // 60)
    fast, slow = [], []
    for road in roads[::step]:
        for end in (0, len(road.xy) // 2, -1):
            x, y = road.xy[end]
            for h in (None, 0.0, 1.2, -2.5):
                fast.append(_call(G._successor, roads, road, x, y, h))
    with _FullScan():
        for road in roads[::step]:
            for end in (0, len(road.xy) // 2, -1):
                x, y = road.xy[end]
                for h in (None, 0.0, 1.2, -2.5):
                    slow.append(_call(G._successor, roads, road, x, y, h))
    assert fast == slow


def test_grid_bag_is_actually_used_and_ordered() -> None:
    roads = _roads("west_coast_usa")
    x, y = roads[0].xy[0]
    bag = G._grid_bag(roads, x, y)
    assert bag is not None
    assert 0 < len(bag) < len(roads)
    order = [i for i, r in enumerate(roads) if any(r is b for b in bag)]
    assert [id(roads[i]) for i in order] == [id(b) for b in bag]


def test_far_query_falls_back_to_full_scan() -> None:
    roads = _roads("small_island")
    xs = [p[0] for r in roads for p in r.xy]
    ys = [p[1] for r in roads for p in r.xy]
    far = [
        (max(xs) + 30.0, max(ys) + 30.0),
        (min(xs) - 5000.0, min(ys) - 5000.0),
        (max(xs) + 1e6, min(ys)),
    ]
    for x, y in far:
        for h in (None, 0.7):
            got = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
            with _FullScan():
                ref = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
            assert got == ref


@pytest.mark.parametrize(
    "x,y",
    [
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (float("inf"), 0.0),
        (0.0, float("-inf")),
        (1e300, -1e300),
    ],
)
def test_non_finite_and_huge_queries_match_full_scan(x: float, y: float) -> None:
    roads = _roads("gridmap_v2")
    assert G._grid_bag(roads, float("nan"), 0.0) is None
    assert G._grid_bag(roads, float("inf"), 0.0) is None
    for h in (None, 0.0, 1.0):
        got = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
        follow_a = G.RoadFollow()
        got_f = _call(G.project_follow, roads, x, y, h, follow_a, 5.0)
        succ = _call(G._successor, roads, roads[0], x, y, h)
        with _FullScan():
            ref = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
            follow_b = G.RoadFollow()
            ref_f = _call(G.project_follow, roads, x, y, h, follow_b, 5.0)
            succ_ref = _call(G._successor, roads, roads[0], x, y, h)
        assert got == ref
        assert got_f == ref_f
        assert succ == succ_ref


def test_empty_single_and_degenerate_roads() -> None:
    cases = [
        [],
        [G.RoadPoly("a", [(0.0, 0.0)], 7.0)],
        [G.RoadPoly("a", [(0.0, 0.0), (0.0, 0.0)], 7.0)],
        [G.RoadPoly("a", [(0.0, 0.0), (0.0, 50.0)], 7.0)],
        [
            G.RoadPoly("a", [(0.0, 0.0), (0.0, 50.0)], 7.0),
            G.RoadPoly("b", [(0.0, 50.0), (0.0, 120.0)], 7.0),
            G.RoadPoly("c", [(0.0, 50.0), (60.0, 50.0)], 7.0),
        ],
    ]
    for roads in cases:
        for x, y, h in ((0.0, 25.0, math.pi / 2), (1.5, 49.0, None), (0.0, 50.0, -1.0), (500.0, 500.0, 0.3)):
            got = [_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h)]
            got += [_call(G._successor, roads, r, x, y, h) for r in roads]
            with _FullScan():
                ref = [_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h)]
                ref += [_call(G._successor, roads, r, x, y, h) for r in roads]
            assert got == ref


def test_ties_keep_map_order() -> None:
    # Two identical parallel roads the same distance from the query: the first
    # in map order wins, as in the full scan.
    a = G.RoadPoly("a", [(0.0, 0.0), (0.0, 100.0)], 7.0)
    b = G.RoadPoly("b", [(0.0, 0.0), (0.0, 100.0)], 7.0)
    far = [G.RoadPoly(f"f{i}", [(900.0 + i, 900.0), (900.0 + i, 950.0)], 7.0) for i in range(5)]
    for roads in ([a, b] + far, [b, a] + far):
        hit = G.project_road(roads, 0.0, 50.0, math.pi / 2)
        assert hit is not None and hit.road_id == roads[0].road_id


def _synthetic_roads(seed: int, count: int) -> list:
    rng = random.Random(seed)
    roads = []
    for i in range(count):
        x0, y0 = rng.uniform(-150, 150), rng.uniform(-150, 150)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ln = rng.uniform(5.0, 300.0)
        n = rng.randint(2, 6)
        pts = [(x0 + ln * k / (n - 1) * math.cos(ang), y0 + ln * k / (n - 1) * math.sin(ang)) for k in range(n)]
        roads.append(G.RoadPoly(f"r{i}", pts, 7.0))
    return roads


def test_far_bag_hits_fall_back_random_synthetic() -> None:
    """Sparse synthetic maps: the cell bag often holds only roads far from the
    query while a closer road sits outside it. The distance guard must fall
    back to the full scan there."""
    rng = random.Random(99)
    checked = 0
    partial_far = 0
    for seed in range(250):
        roads = _synthetic_roads(seed, rng.randint(3, 8))
        for _ in range(6):
            x, y = rng.uniform(-200, 200), rng.uniform(-200, 200)
            h = None if rng.random() < 0.2 else rng.uniform(-math.pi, math.pi)
            bag = G._grid_bag(roads, x, y)
            if bag and len(bag) < len(roads):
                best = G._nearest_scan(bag, x, y, h)
                if best is None or best.dist_m > G._GRID_SAFE_M:
                    partial_far += 1
            got = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
            follow_a = G.RoadFollow()
            got_f = _call(G.project_follow, roads, x, y, h, follow_a, 5.0)
            with _FullScan():
                ref = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
                follow_b = G.RoadFollow()
                ref_f = _call(G.project_follow, roads, x, y, h, follow_b, 5.0)
            assert got == ref, (seed, x, y, h)
            assert got_f == ref_f, (seed, x, y, h)
            checked += 1
    assert checked == 1500
    assert partial_far > 0  # the fallback branch was exercised


def test_successor_with_nan_tip_matches_full_scan() -> None:
    """A NaN pose can make the forward tip NaN; the bag must be disabled there."""
    roads = _roads("gridmap_v2")
    checked = 0
    for road in roads[:60]:
        for x, y in ((float("nan"), 0.0), (0.0, float("nan")), (float("inf"), road.xy[0][1])):
            for h in (None, 0.5):
                got = _call(G._successor, roads, road, x, y, h)
                with _FullScan():
                    ref = _call(G._successor, roads, road, x, y, h)
                assert got == ref
                checked += 1
    assert checked > 0


def test_bag_hit_between_20_and_42m_falls_back() -> None:
    """Found by random search: the only bag road is 44.99 m away while a road
    outside the bag is 44.41 m away. A guard looser than the ~42 m probed
    exclusion distance would return the wrong road."""
    roads = [
        G.RoadPoly("r0", [(104.52132, 20.416768), (143.59315, -21.643234), (182.66498, -63.703235), (221.736809, -105.763236)], 7.0),
        G.RoadPoly("r1", [(-56.371822, -77.414512), (-46.581744, -40.278614), (-36.791666, -3.142716), (-27.001588, 33.993182), (-17.21151, 71.129079)], 7.0),
        G.RoadPoly("r2", [(-77.431494, 51.250982), (-135.849118, 62.937168), (-194.266742, 74.623354), (-252.684365, 86.30954), (-311.101989, 97.995726), (-369.519613, 109.681912)], 7.0),
    ]
    x, y = -80.21366746737372, 6.346390837748714
    bag = G._grid_bag(roads, x, y)
    assert bag is not None and [b.road_id for b in bag] == ["r2"]
    for h in (None, 0.4):
        got_hit = G.project_road(roads, x, y, h)
        assert got_hit is not None and got_hit.road_id == "r1"
        got = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
        with _FullScan():
            ref = (_call(G.project_road, roads, x, y, h), _call(G._acquire, roads, x, y, h))
        assert got == ref


def test_unreferenced_public_compat_symbols_kept() -> None:
    # Repo-wide rg audit: these public symbols have no in-repo caller but are
    # public API, so they are intentionally kept.
    from python.runtime import paths

    for name in ("TECH_GVD_TAIL", "DRIVE_GVD_TAIL", "tech_gvd_docs_path", "drive_gvd_docs_path", "resolved_lua_bus"):
        assert hasattr(paths, name)
    from python.debug import gt_logger

    assert hasattr(gt_logger, "polys_from_network")  # re-export used by road_dump / tests
