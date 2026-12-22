"""Fail-first offline tests for Universal Drop-a-Pin Destination Router (python/nav/pin_router.py).

Covers:
  1. Strict input validation (NaN/Inf, malformed/empty graphs, duplicate/zero-length edges, bad coords/config)
  2. Custom mod-map routing: one-way vs two-way edges, loops, length vs speed/time weighting, same-edge sub-segment
  3. Off-road snapping metadata, max_snap_dist_m rejection, and disconnected island / one-way unreachability
  4. Live RouteTracker: projection, remaining distance, route_intent.py compatibility, off-route auto-reroute, arrival
  5. Real BeamNG map fixture (tests/fixtures/roads/gridmap_v2.json.gz) end-to-end routing + off-route reroute + arrival
  6. Default-OFF live BeamNG adapter hook (zero beamngpy import) + cross-platform RSS budget check (<= 12 GB)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import gvd_test_env  # noqa: E402

GRIDMAP_FIXTURE = REPO / "tests" / "fixtures" / "roads" / "gridmap_v2.json.gz"


def _make_custom_mod_map() -> dict:
    """Synthetic mod-map with:
    - Fast highway detour (A -> H -> C: 140m @ 35 m/s = 4.0s) vs slow short road (A -> B -> C: 100m @ 5 m/s = 20.0s)
    - One-way loop (C -> D -> E -> C) where D -> C requires going through E
    - 90-degree left turn at junction B (A->B east, B->C north, B->S south -> degree(B)=3)
    - Disconnected island (I1 <-> I2) far away
    """
    return {
        "nodes": {
            "A": [0.0, 0.0],
            "B": [50.0, 0.0],
            "C": [50.0, 50.0],
            "S": [50.0, -40.0],
            "H": [0.0, 70.0],
            "D": [100.0, 50.0],
            "E": [100.0, 100.0],
            "I1": [500.0, 500.0],
            "I2": [560.0, 500.0],
        },
        "edges": [
            {"src": "A", "dst": "B", "oneway": False, "speed_limit_mps": 5.0, "road_id": "local_ab"},
            {"src": "B", "dst": "C", "oneway": False, "speed_limit_mps": 5.0, "road_id": "local_bc"},
            {"src": "B", "dst": "S", "oneway": False, "speed_limit_mps": 10.0, "road_id": "branch_bs"},
            {"src": "A", "dst": "H", "oneway": False, "speed_limit_mps": 35.0, "road_id": "hwy_ah"},
            {"src": "H", "dst": "C", "oneway": False, "speed_limit_mps": 35.0, "road_id": "hwy_hc"},
            # One-way loop C -> D -> E -> C
            {"src": "C", "dst": "D", "oneway": True, "speed_limit_mps": 15.0, "road_id": "loop_cd"},
            {"src": "D", "dst": "E", "oneway": True, "speed_limit_mps": 15.0, "road_id": "loop_de"},
            {"src": "E", "dst": "C", "oneway": True, "speed_limit_mps": 15.0, "road_id": "loop_ec"},
            # Disconnected island
            {"src": "I1", "dst": "I2", "oneway": False, "speed_limit_mps": 10.0, "road_id": "island"},
        ],
    }


def _expect_error(exc_cls, fn, msg: str) -> None:
    try:
        fn()
    except exc_cls:
        return
    raise AssertionError(f"expected {exc_cls.__name__}: {msg}")


def test_input_validation_and_error_handling() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError

    # Bad configs
    _expect_error(PinRouterError, lambda: PinRouterConfig(junction_radius_m=-1.0), "negative junction_radius_m")
    _expect_error(PinRouterError, lambda: PinRouterConfig(off_route_threshold_m=0.0), "zero off_route_threshold_m")
    _expect_error(PinRouterError, lambda: PinRouterConfig(arrival_radius_m=float("nan")), "NaN arrival_radius_m")
    _expect_error(PinRouterError, lambda: PinRouterConfig(default_speed_mps=float("inf")), "Inf speed")
    _expect_error(PinRouterError, lambda: PinRouterConfig(weight_mode="bogus"), "unknown weight_mode")
    _expect_error(PinRouterError, lambda: PinRouterConfig(off_road_warn_m=True), "bool config rejected")

    # Empty / malformed graphs
    _expect_error(PinRouterError, lambda: NavGraph.from_payload({}), "empty dict")
    _expect_error(PinRouterError, lambda: NavGraph.from_payload({"nodes": {}, "edges": []}), "empty nodes/edges")
    _expect_error(
        PinRouterError,
        lambda: NavGraph.from_payload({"nodes": {"A": [float("nan"), 0.0], "B": [10.0, 0.0]}, "edges": [{"src": "A", "dst": "B"}]}),
        "NaN node coord",
    )
    _expect_error(
        PinRouterError,
        lambda: NavGraph.from_payload({"nodes": {"A": [0.0, 0.0], "B": [0.0, 0.0]}, "edges": [{"src": "A", "dst": "B"}]}),
        "zero-length edge",
    )
    _expect_error(
        PinRouterError,
        lambda: NavGraph.from_payload({"nodes": {"A": [0.0, 0.0]}, "edges": [{"src": "A", "dst": "A"}]}),
        "self-loop edge",
    )
    _expect_error(
        PinRouterError,
        lambda: NavGraph.from_payload({
            "nodes": {"A": [0.0, 0.0], "B": [10.0, 0.0]},
            "edges": [{"src": "A", "dst": "B", "oneway": True}, {"src": "A", "dst": "B", "oneway": True}],
        }),
        "duplicate directed edge",
    )
    _expect_error(
        PinRouterError,
        lambda: NavGraph.from_payload({
            "nodes": {"A": [0.0, 0.0], "B": [10.0, 0.0]},
            "edges": [{"src": "A", "dst": "MISSING"}],
        }),
        "unknown dst node",
    )

    # Bad query coordinates
    g = NavGraph.from_payload(_make_custom_mod_map())
    router = PinRouter(g)
    _expect_error(PinRouterError, lambda: router.snap_point((float("nan"), 0.0)), "NaN snap query")
    _expect_error(PinRouterError, lambda: router.snap_point((float("inf"), 0.0)), "Inf snap query")
    _expect_error(PinRouterError, lambda: router.route((0.0, 0.0), (float("nan"), 5.0)), "NaN pin")
    print("PASS test_input_validation_and_error_handling")


def test_weighting_oneway_loops_and_same_edge_routing() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig

    g = NavGraph.from_payload(_make_custom_mod_map())

    # Length mode picks shorter A -> B -> C (100m)
    r_len = PinRouter(g, PinRouterConfig(weight_mode="length"))
    plan_len = r_len.route((0.0, 0.0), (50.0, 50.0))
    assert plan_len.node_ids == ("A", "B", "C"), f"expected A->B->C, got {plan_len.node_ids}"
    assert abs(plan_len.total_length_m - 100.0) < 1e-6

    # Time mode picks faster highway A -> H -> C (~123.85m @ 35 m/s = 3.54s vs 20.0s)
    r_time = PinRouter(g, PinRouterConfig(weight_mode="time"))
    plan_time = r_time.route((0.0, 0.0), (50.0, 50.0))
    assert plan_time.node_ids == ("A", "H", "C"), f"expected A->H->C, got {plan_time.node_ids}"
    assert plan_time.estimated_time_s < plan_len.estimated_time_s

    # One-way loop: D -> C cannot reverse C->D; must travel D -> E -> C
    plan_loop = r_len.route((100.0, 50.0), (50.0, 50.0))
    assert plan_loop.node_ids == ("D", "E", "C"), f"expected D->E->C one-way loop, got {plan_loop.node_ids}"
    expected_loop_len = 50.0 + math.hypot(50.0, 50.0)
    assert abs(plan_loop.total_length_m - expected_loop_len) < 1e-5

    # Same-edge sub-segment routing (both points mid-edge on A -> B)
    plan_same = r_len.route((10.0, 2.0), (40.0, -1.0))
    assert abs(plan_same.total_length_m - 30.0) < 1e-6
    assert np.allclose(plan_same.polyline_xy[0], [10.0, 0.0], atol=1e-6)
    assert np.allclose(plan_same.polyline_xy[-1], [40.0, 0.0], atol=1e-6)

    # Same-edge reverse on a ONE-WAY edge (C->D): from (85, 50) to (65, 50) MUST loop D->E->C!
    plan_ow_rev = r_len.route((85.0, 50.0), (65.0, 50.0))
    assert plan_ow_rev.total_length_m > 100.0, f"one-way reverse cheated: {plan_ow_rev.total_length_m}"
    assert "E" in plan_ow_rev.node_ids
    print("PASS test_weighting_oneway_loops_and_same_edge_routing")


def test_offroad_snap_and_disconnected_island_rejection() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError

    g = NavGraph.from_payload(_make_custom_mod_map())
    assert len(g.connected_components()) == 2

    router = PinRouter(g, PinRouterConfig(off_road_warn_m=10.0))
    # Query 25m past segment endpoint -> t must clip to 0.0 (not extrapolate along infinite line)
    end_snap = router.snap_point((-25.0, 0.0))
    assert end_snap.edge_t == 0.0 and abs(end_snap.snapped_xy[0]) < 1e-6 and abs(end_snap.snapped_xy[1]) < 1e-6
    assert abs(end_snap.snap_dist_m - 25.0) < 1e-6

    # Off-road pin 25m south of A->B warns but routes cleanly
    plan = router.route((5.0, 0.0), (25.0, -25.0))
    assert plan.dest_snap.is_off_road is True
    assert abs(plan.dest_snap.snap_dist_m - 25.0) < 1e-6
    assert "dest_off_road" in plan.warnings
    assert "origin_off_road" not in plan.warnings

    # Strict max_snap_dist_m rejects far off-road pin
    strict_router = PinRouter(g, PinRouterConfig(max_snap_dist_m=10.0))
    _expect_error(PinRouterError, lambda: strict_router.route((5.0, 0.0), (25.0, -25.0)), "exceeds max_snap_dist_m")

    # Disconnected island raises clean PinRouterError
    _expect_error(PinRouterError, lambda: router.route((0.0, 0.0), (520.0, 500.0)), "disconnected island")
    print("PASS test_offroad_snap_and_disconnected_island_rejection")


def test_live_route_tracker_intent_reroute_and_arrival() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError, RouteTracker
    from python.sensors.route_intent import RESULT_KEYS, TURNS

    g = NavGraph.from_payload(_make_custom_mod_map())
    router = PinRouter(
        g,
        PinRouterConfig(weight_mode="length", off_route_threshold_m=15.0, arrival_radius_m=8.0),
    )
    tracker = RouteTracker(router, origin_xy=(0.0, 0.0), destination_xy=(50.0, 50.0))

    # With tight lookahead (10m) at 30m before junction -> must NOT emit premature turn
    tight_router = PinRouter(g, PinRouterConfig(weight_mode="length", lookahead_m=10.0))
    tight_tracker = RouteTracker(tight_router, origin_xy=(0.0, 0.0), destination_xy=(50.0, 50.0))
    p_far = tight_tracker.update(20.0, 1.0, 0.0)
    assert p_far.intent["turn"] == "none" and p_far.intent["next_jct_m"] is None

    # Approaching junction B heading east (yaw=0): B->C is 90 deg CCW -> "left"
    p1 = tracker.update(20.0, 1.0, 0.0)
    assert set(p1.intent.keys()) == RESULT_KEYS
    assert p1.intent["turn"] in TURNS
    assert p1.intent["turn"] == "left", f"expected left turn at B, got {p1.intent}"
    assert p1.intent["next_jct_m"] is not None and abs(p1.intent["next_jct_m"] - 30.0) < 1e-3
    assert abs(p1.remaining_m - 80.0) < 1e-3
    assert p1.off_route is False and p1.rerouted is False and p1.arrived is False

    # Deviate >15m onto highway A->H at (0, 35): triggers automatic off-route reroute!
    p2 = tracker.update(0.0, 35.0, math.pi / 2.0)
    assert p2.off_route is True
    assert p2.rerouted is True
    assert p2.reroute_count == 1
    assert "H" in tracker.active_plan.node_ids
    assert p2.lateral_error_m < 1e-3  # re-projected onto fresh route

    # Arrive at destination (50, 50)
    p3 = tracker.update(49.0, 48.0, 0.0)
    assert p3.arrived is True
    assert p3.rerouted is False

    # Bad pose raises PinRouterError
    _expect_error(PinRouterError, lambda: tracker.update(float("nan"), 0.0, 0.0), "NaN ego pose")
    print("PASS test_live_route_tracker_intent_reroute_and_arrival")


def test_real_beamng_gridmap_v2_end_to_end() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, RouteTracker
    from python.sensors.route_intent import RESULT_KEYS, TURNS

    if not GRIDMAP_FIXTURE.is_file():
        gvd_test_env.skip_check("gridmap_v2_fixture", f"missing {GRIDMAP_FIXTURE}")
        return

    import gzip, json

    with gzip.open(GRIDMAP_FIXTURE, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    g = NavGraph.from_file(GRIDMAP_FIXTURE, junction_radius_m=8.0)
    assert len(g.nodes) > 500
    assert len(g.edges) > 500

    # Pick spawn and a distant reachable node (>200m away) from the same connected component
    spawn_xy = (float(raw["spawn"]["pos"][0]), float(raw["spawn"]["pos"][1]))
    router = PinRouter(g, PinRouterConfig(weight_mode="length", off_route_threshold_m=15.0, arrival_radius_m=10.0))
    spawn_snap = router.snap_point(spawn_xy)

    # Find largest reachable node >= 250m from spawn in spawn's component
    comps = g.connected_components()
    spawn_comp = next(c for c in comps if spawn_snap.nearest_node in c)
    best_dst = None
    best_d = 0.0
    for nid in spawn_comp:
        nx, ny = g.nodes[nid]
        d = math.hypot(nx - spawn_xy[0], ny - spawn_xy[1])
        if d > best_d:
            best_d = d
            best_dst = (nx, ny)
    assert best_dst is not None and best_d > 200.0, f"expected >200m route on gridmap_v2, got {best_d}"

    tracker = RouteTracker(router, origin_xy=spawn_xy, destination_xy=best_dst)
    plan = tracker.active_plan
    assert plan.total_length_m >= best_d - 1e-3
    assert plan.polyline_xy.shape[0] >= 3
    assert np.all(np.diff(plan.cum_dist_m) >= -1e-9)

    # Step 1: mid-route on polyline
    mid_idx = len(plan.polyline_xy) // 2
    mx, my = float(plan.polyline_xy[mid_idx, 0]), float(plan.polyline_xy[mid_idx, 1])
    nx_p, ny_p = float(plan.polyline_xy[min(mid_idx + 1, len(plan.polyline_xy) - 1), 0]), float(
        plan.polyline_xy[min(mid_idx + 1, len(plan.polyline_xy) - 1), 1]
    )
    yaw = math.atan2(ny_p - my, nx_p - mx)
    prog_mid = tracker.update(mx, my, yaw)
    assert prog_mid.arrived is False and prog_mid.off_route is False
    assert prog_mid.remaining_m < plan.total_length_m
    assert set(prog_mid.intent.keys()) == RESULT_KEYS and prog_mid.intent["turn"] in TURNS

    # Step 2: take a genuine wrong turn onto another gridmap_v2 road >30m off the active polyline -> auto-reroute!
    off_xy = None
    for nid in spawn_comp:
        ox, oy = g.nodes[nid]
        d_poly = float(np.hypot(plan.polyline_xy[:, 0] - ox, plan.polyline_xy[:, 1] - oy).min())
        d_dst = math.hypot(ox - best_dst[0], oy - best_dst[1])
        if d_poly > 30.0 and d_dst > 50.0:
            off_xy = (ox, oy)
            break
    assert off_xy is not None, "expected a gridmap_v2 road node >30m off active route"
    prog_off = tracker.update(off_xy[0], off_xy[1], yaw)
    assert prog_off.off_route is True and prog_off.rerouted is True and prog_off.reroute_count == 1

    # Step 3: arrive at destination
    prog_arr = tracker.update(best_dst[0], best_dst[1], yaw)
    assert prog_arr.arrived is True
    print(
        f"PASS test_real_beamng_gridmap_v2_end_to_end "
        f"(nodes={len(g.nodes)}, edges={len(g.edges)}, route_len={plan.total_length_m:.1f}m, "
        f"intent={prog_mid.intent})"
    )


def test_default_off_live_adapter_and_rss_budget() -> None:
    import python.nav.pin_router as pr_mod
    from python.nav.pin_router import BeamNGNavGraphAdapter, NavGraph

    # Ensure beamngpy is NOT imported by pin_router
    assert "beamngpy" not in sys.modules

    called = {"n": 0}

    class _FakeScenario:
        def get_road_network(self):
            called["n"] += 1
            return _make_custom_mod_map()

    # Default OFF: strict no-op, never touches scenario
    adapter_off = BeamNGNavGraphAdapter()
    assert adapter_off.enabled is False
    assert adapter_off.fetch_graph(_FakeScenario()) is None
    assert called["n"] == 0

    # Opt-in ON: dynamically loads from live scenario without importing beamngpy
    adapter_on = BeamNGNavGraphAdapter(enabled=True)
    g = adapter_on.fetch_graph(_FakeScenario())
    assert isinstance(g, NavGraph) and called["n"] == 1
    assert "beamngpy" not in sys.modules

    # Cross-platform RSS helper stays well under 12 GB and works even when _resource is None (Windows)
    rss_mb = pr_mod._current_rss_mb()
    assert rss_mb <= 12288.0, f"RSS exceeded 12GB budget: {rss_mb:.1f} MB"
    orig_res = pr_mod._resource
    try:
        pr_mod._resource = None
        fallback_rss = pr_mod._current_rss_mb()
        assert isinstance(fallback_rss, float) and fallback_rss >= 0.0
    finally:
        pr_mod._resource = orig_res
    print(f"PASS test_default_off_live_adapter_and_rss_budget (rss={rss_mb:.1f}MB)")




def test_beamng_road_network_flags_and_junction_linking() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError

    payload = {
        "map_name": "synthetic_custom_mod_map",
        "road_network": {
            "oneway_flipped": {
                "drivability": 1.0,
                "oneWay": "1",
                "flipDirection": "1",
                "nodes": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]],
            },
            "loop_track": {
                "drivability": 1.0,
                "looped": "1",
                "nodes": [[100.0, 0.0, 0.0], [130.0, 0.0, 0.0], [115.0, 25.0, 0.0]],
            },
            "hidden_service": {
                "drivability": 1.0,
                "hiddenInNavi": "1",
                "nodes": [[500.0, 500.0, 0.0], [550.0, 500.0, 0.0]],
            },
            "mud_trail": {
                "drivability": 0.05,
                "nodes": [[600.0, 600.0, 0.0], [650.0, 600.0, 0.0]],
            },
            "jct_west": {
                "drivability": 1.0,
                "nodes": [[0.0, 200.0, 0.0], [50.0, 200.0, 0.0]],
            },
            "jct_east": {
                "drivability": 1.0,
                "nodes": [[53.0, 200.0, 0.0], [100.0, 200.0, 0.0]],
            },
        },
    }
    g = NavGraph.from_payload(payload, min_drivability=0.2, junction_radius_m=5.0)
    road_ids = {e.road_id for e in g.edges}
    assert "hidden_service" not in road_ids, "hiddenInNavi road must be filtered out"
    assert "mud_trail" not in road_ids, "low-drivability road must be filtered out"

    router = PinRouter(g, PinRouterConfig(weight_mode="length"))

    # oneWay="1" + flipDirection="1" => (50,0)->(0,0) allowed, (0,0)->(50,0) blocked
    ok = router.route((50.0, 0.0), (0.0, 0.0))
    assert abs(ok.total_length_m - 50.0) < 1e-6
    _expect_error(PinRouterError, lambda: router.route((0.0, 0.0), (50.0, 0.0)), "flipped oneWay")

    # looped="1" => direct closing edge (115,25)->(100,0) (~29.15m), not ~59.15m around triangle
    loop_plan = router.route((115.0, 25.0), (100.0, 0.0))
    assert loop_plan.total_length_m < 35.0, f"expected looped closing edge <35m, got {loop_plan.total_length_m}"

    # Spatial junction linking bridges the 3m gap between jct_west and jct_east
    jct_plan = router.route((0.0, 200.0), (100.0, 200.0))
    assert abs(jct_plan.total_length_m - 100.0) < 1e-5
    print("PASS test_beamng_road_network_flags_and_junction_linking")


def main() -> int:
    tests = [
        test_input_validation_and_error_handling,
        test_beamng_road_network_flags_and_junction_linking,
        test_weighting_oneway_loops_and_same_edge_routing,
        test_offroad_snap_and_disconnected_island_rejection,
        test_live_route_tracker_intent_reroute_and_arrival,
        test_real_beamng_gridmap_v2_end_to_end,
        test_default_off_live_adapter_and_rss_budget,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} Universal Pin Router tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
