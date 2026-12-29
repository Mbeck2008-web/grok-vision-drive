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

    def _fake_provider():
        called["n"] += 1
        return _make_custom_mod_map()

    # Default OFF: strict no-op, never touches provider or mapping
    adapter_off = BeamNGNavGraphAdapter()
    assert adapter_off.enabled is False
    assert adapter_off.fetch_graph(_fake_provider) is None
    assert adapter_off.fetch_graph(_make_custom_mod_map()) is None
    assert called["n"] == 0

    # Opt-in ON: accepts a zero-arg callable provider (e.g. road_loader cache) or mapping
    adapter_on = BeamNGNavGraphAdapter(enabled=True)
    g = adapter_on.fetch_graph(_fake_provider)
    assert isinstance(g, NavGraph) and called["n"] == 1
    g_map = adapter_on.fetch_graph(_make_custom_mod_map())
    assert isinstance(g_map, NavGraph) and len(g_map.nodes) == len(g.nodes)
    try:
        adapter_on.fetch_graph(12345)
        raise AssertionError("expected PinRouterError on invalid source")
    except pr_mod.PinRouterError:
        pass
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




def test_physical_junctions_and_gridmap_connectivity() -> None:
    import gzip, json
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError

    # 1. Exact coincident T-junction (d = 0) -> single component, 0 zero-length edges
    t_exact = {
        "road_network": {
            "main": {"drivability": 1.0, "nodes": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [100.0, 0.0, 0.0]]},
            "side": {"drivability": 1.0, "nodes": [[50.0, 0.0, 0.0], [50.0, 40.0, 0.0]]},
        }
    }
    gt = NavGraph.from_payload(t_exact, junction_radius_m=6.0)
    assert len(gt.connected_components()) == 1
    pt = PinRouter(gt, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (50.0, 40.0))
    assert abs(pt.total_length_m - 90.0) < 1e-5

    # 2. Exact coincident end-to-end roads (d = 0)
    e2e = {
        "road_network": {
            "r1": {"drivability": 1.0, "nodes": [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]},
            "r2": {"drivability": 1.0, "nodes": [[40.0, 0.0, 0.0], [80.0, 0.0, 0.0]]},
        }
    }
    ge = NavGraph.from_payload(e2e, junction_radius_m=6.0)
    assert len(ge.connected_components()) == 1
    pe = PinRouter(ge, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (80.0, 0.0))
    assert abs(pe.total_length_m - 80.0) < 1e-5

    # 3. Mid-segment T-junction: side road ends 0.1m from middle of a 40m segment (20m from existing nodes!)
    t_mid = {
        "road_network": {
            "main": {"drivability": 1.0, "nodes": [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]},
            "side": {"drivability": 1.0, "nodes": [[20.0, 0.1, 0.0], [20.0, 30.0, 0.0]]},
        }
    }
    gm = NavGraph.from_payload(t_mid, junction_radius_m=6.0)
    assert len(gm.connected_components()) == 1
    pm = PinRouter(gm, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (20.0, 30.0))
    assert abs(pm.total_length_m - 50.0) < 1e-3

    # 4. Mid-span X-crossing at grade (z=0) connects; Z-separated overpass (z=6m) stays separate
    x_grade = {
        "road_network": {
            "ew": {"drivability": 1.0, "nodes": [[0.0, 20.0, 0.0], [40.0, 20.0, 0.0]]},
            "ns": {"drivability": 1.0, "nodes": [[20.0, 0.0, 0.0], [20.0, 40.0, 0.0]]},
        }
    }
    gx = NavGraph.from_payload(x_grade, junction_radius_m=6.0)
    assert len(gx.connected_components()) == 1
    px = PinRouter(gx, PinRouterConfig(weight_mode="length")).route((0.0, 20.0), (20.0, 40.0))
    assert abs(px.total_length_m - 40.0) < 1e-5

    x_overpass = {
        "road_network": {
            "lower": {"drivability": 1.0, "nodes": [[0.0, 20.0, 0.0], [40.0, 20.0, 0.0]]},
            "upper": {"drivability": 1.0, "nodes": [[20.0, 0.0, 6.0], [20.0, 40.0, 6.0]]},
        }
    }
    go = NavGraph.from_payload(x_overpass, junction_radius_m=6.0)
    assert len(go.connected_components()) == 2
    _expect_error(
        PinRouterError,
        lambda: PinRouter(go, PinRouterConfig(weight_mode="length")).route((0.0, 20.0), (20.0, 40.0)),
        "overpass Z separation",
    )

    # 5. Exact-radius boundary (d == 6.0 at junction_radius_m=6.0) must link (kills <= -> < mutant)
    exact_rad = {
        "road_network": {
            "a": {"drivability": 1.0, "nodes": [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]},
            "b": {"drivability": 1.0, "nodes": [[26.0, 0.0, 0.0], [50.0, 0.0, 0.0]]},
        }
    }
    gr = NavGraph.from_payload(exact_rad, junction_radius_m=6.0)
    assert len(gr.connected_components()) == 1
    pr = PinRouter(gr, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (50.0, 0.0))
    assert abs(pr.total_length_m - 50.0) < 1e-5

    # 6. Nearest target selection per road (kills nearest -> farthest mutant)
    near_vs_far = {
        "road_network": {
            "main": {"drivability": 1.0, "nodes": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, -3.0, 0.0], [20.0, -3.0, 0.0]]},
            "branch": {"drivability": 1.0, "nodes": [[10.0, 2.0, 0.0], [10.0, 30.0, 0.0]]},
        }
    }
    gnf = NavGraph.from_payload(near_vs_far, junction_radius_m=6.0)
    pnf = PinRouter(gnf, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (10.0, 30.0))
    # Nearest segment point is (10,0) (d=2m -> total 40.0m); farthest in-radius segment is (10,-3)->(20,-3) (d=5m -> total 46.0m)
    assert abs(pnf.total_length_m - 40.0) < 1e-3, f"expected nearest link ~40m, got {pnf.total_length_m}"

    # 7. Same-road hairpin must NOT self-shortcut across a 3m gap (kills same-road link mutant)
    hairpin = {
        "road_network": {
            "u_turn": {
                "drivability": 1.0,
                "nodes": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [50.0, 3.0, 0.0], [0.0, 3.0, 0.0]],
            },
            "dummy": {"drivability": 1.0, "nodes": [[500.0, 500.0, 0.0], [550.0, 500.0, 0.0]]},
        }
    }
    ghp = NavGraph.from_payload(hairpin, junction_radius_m=6.0)
    php = PinRouter(ghp, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (0.0, 3.0))
    assert abs(php.total_length_m - 103.0) < 1e-3, f"hairpin self-shortcutted: {php.total_length_m}"

    # 8. Real BeamNG gridmap_v2.json.gz at default junction_radius_m=6.0: road 970359 -> 970364 & 970362
    if GRIDMAP_FIXTURE.is_file():
        with gzip.open(GRIDMAP_FIXTURE, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        rn = raw["road_network"]
        g_gm = NavGraph.from_payload(raw, junction_radius_m=6.0)
        assert len(g_gm.connected_components()) == 1, f"expected 1 component on gridmap_v2, got {len(g_gm.connected_components())}"
        r_gm = PinRouter(g_gm, PinRouterConfig(weight_mode="length"))
        p_59 = rn["970359.0"]["edges"][0]["middle"][:2]
        p_64 = rn["970364.0"]["edges"][0]["middle"][:2]
        p_62 = rn["970362.0"]["edges"][0]["middle"][:2]
        assert r_gm.route(p_59, p_64).total_length_m > 10.0
        assert r_gm.route(p_59, p_62).total_length_m > 10.0
    print("PASS test_physical_junctions_and_gridmap_connectivity")


def test_arrival_progress_and_yaw_disambiguation() -> None:
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, RouteTracker

    # 1. Near-pin-far-by-road: straight-line dist to pin is <10m at start, but road route is ~780m
    long_loop = {
        "nodes": {
            "S": [0.0, 0.0],
            "A": [0.0, 390.0],
            "B": [10.0, 390.0],
            "C": [10.0, 5.0],
            "D": [8.0, 5.0],
        },
        "edges": [
            {"src": "S", "dst": "A", "oneway": True},
            {"src": "A", "dst": "B", "oneway": True},
            {"src": "B", "dst": "C", "oneway": True},
            {"src": "C", "dst": "D", "oneway": True},
        ],
    }
    g = NavGraph.from_payload(long_loop)
    r = PinRouter(g, PinRouterConfig(weight_mode="length", arrival_radius_m=10.0, off_route_threshold_m=20.0))
    tr = RouteTracker(r, origin_xy=(0.0, 0.0), destination_xy=(8.0, 5.0))
    assert tr.active_plan.total_length_m > 750.0
    # At (0, 4) heading north: straight-line distance to pin (8,5) is 8.06m <= 10m, but remaining is ~783m!
    p_start = tr.update(0.0, 4.0, math.pi / 2.0)
    assert p_start.arrived is False, f"false early arrival at start: {p_start}"
    assert p_start.remaining_m > 700.0
    # After traversing to (9.5, 5.0) heading west -> arrived!
    p_end = tr.update(9.5, 5.0, math.pi)
    assert p_end.arrived is True and p_end.remaining_m <= 10.0

    # 2. Intent must be cleared on arrival even when a junction is right ahead (kills M35)
    t_graph = {
        "nodes": {"S": [0.0, 0.0], "J": [50.0, 0.0], "N": [50.0, 8.0], "E": [100.0, 0.0]},
        "edges": [
            {"src": "S", "dst": "J"},
            {"src": "J", "dst": "N"},
            {"src": "J", "dst": "E"},
        ],
    }
    gt = NavGraph.from_payload(t_graph)
    rt = PinRouter(gt, PinRouterConfig(weight_mode="length", arrival_radius_m=15.0))
    trt2 = RouteTracker(rt, origin_xy=(0.0, 0.0), destination_xy=(50.0, 8.0))
    assert trt2.active_plan.node_ids == ("S", "J", "N")
    # At (47,0): remaining=11m <= 15m -> arrived=True, while J is 3m ahead (would emit 'left' if not cleared!)
    p_arr = trt2.update(47.0, 0.0, 0.0)
    assert p_arr.arrived is True
    assert p_arr.intent == {"turn": "none", "next_jct_m": None}, f"intent not cleared on arrival: {p_arr.intent}"

    # 3. ego_yaw_rad disambiguates opposing parallel legs 2m apart
    opposing = {
        "nodes": {"A": [0.0, 0.0], "B": [100.0, 0.0], "C": [100.0, 2.0], "D": [0.0, 2.0]},
        "edges": [
            {"src": "A", "dst": "B", "oneway": True},
            {"src": "B", "dst": "C", "oneway": True},
            {"src": "C", "dst": "D", "oneway": True},
        ],
    }
    go = NavGraph.from_payload(opposing)
    ro = PinRouter(go, PinRouterConfig(weight_mode="length", off_route_threshold_m=15.0, arrival_radius_m=5.0))
    tro = RouteTracker(ro, origin_xy=(0.0, 0.0), destination_xy=(0.0, 2.0))
    p_out = tro.update(50.0, 1.0, 0.0)        # heading east -> outbound leg A->B
    p_ret = tro.update(50.0, 1.0, math.pi)    # heading west -> return leg C->D
    assert abs(p_out.traveled_m - 50.0) < 1.0 and p_out.remaining_m > 140.0
    assert p_ret.traveled_m > 140.0 and abs(p_ret.remaining_m - 50.0) < 1.0
    print("PASS test_arrival_progress_and_yaw_disambiguation")


def test_astar_optimality_vs_dijkstra_and_minor_invariants() -> None:
    import heapq
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, RouteTracker

    # Brute-force Dijkstra oracle (zero heuristic)
    def dijkstra_cost(g: NavGraph, src: str, dst: str, mode: str) -> float:
        pq = [(0.0, src)]
        best = {src: 0.0}
        while pq:
            c, u = heapq.heappop(pq)
            if u == dst:
                return c
            if c > best[u] + 1e-12:
                continue
            for v, length_m, spd, _ei in g.adj[u]:
                nc = c + (length_m / spd if mode == "time" else length_m)
                if nc < best.get(v, math.inf) - 1e-12:
                    best[v] = nc
                    heapq.heappush(pq, (nc, v))
        raise AssertionError("unreachable")

    # Trap graph where inadmissible heuristic (x50 or unscaled time) greedily picks suboptimal direct edge!
    trap = {
        "nodes": {
            "S": [0.0, 0.0],
            "M1": [50.0, 0.0],      # direct toward goal, but VERY slow (2 m/s) or long zig-zag
            "M2": [100.0, 0.0],
            "D": [120.0, 0.0],
            "H1": [0.0, 80.0],      # goes perpendicular AWAY from goal first, then super fast (40 m/s)!
            "H2": [120.0, 80.0],
        },
        "edges": [
            {"src": "S", "dst": "M1", "speed_limit_mps": 5.0},
            {"src": "M1", "dst": "M2", "speed_limit_mps": 5.0},
            {"src": "M2", "dst": "D", "speed_limit_mps": 5.0},
            {"src": "S", "dst": "H1", "speed_limit_mps": 40.0},
            {"src": "H1", "dst": "H2", "speed_limit_mps": 40.0},
            {"src": "H2", "dst": "D", "speed_limit_mps": 40.0},
        ],
    }
    gt = NavGraph.from_payload(trap)
    # Length mode optimality (also test a length trap: S->W(80,0)->D(100,0) via detour vs S->Q(50,60)->D)
    plan_t = PinRouter(gt, PinRouterConfig(weight_mode="time")).route((0.0, 0.0), (120.0, 0.0))
    opt_t = dijkstra_cost(gt, "S", "D", "time")
    assert abs(plan_t.estimated_time_s - opt_t) < 1e-6, f"time A* suboptimal: {plan_t.estimated_time_s} vs {opt_t}"

    len_trap = {
        "nodes": {
            "S": [0.0, 0.0],
            "T1": [90.0, 0.0],     # looks close to D(100,0), then detours far north!
            "T2": [90.0, 80.0],
            "D": [100.0, 0.0],
            "B1": [0.0, -30.0],    # moves away first, then shorter total length
            "B2": [100.0, -30.0],
        },
        "edges": [
            {"src": "S", "dst": "T1"},
            {"src": "T1", "dst": "T2"},
            {"src": "T2", "dst": "D"},
            {"src": "S", "dst": "B1"},
            {"src": "B1", "dst": "B2"},
            {"src": "B2", "dst": "D"},
        ],
    }
    gl = NavGraph.from_payload(len_trap)
    plan_l = PinRouter(gl, PinRouterConfig(weight_mode="length")).route((0.0, 0.0), (100.0, 0.0))
    opt_l = dijkstra_cost(gl, "S", "D", "length")
    assert abs(plan_l.total_length_m - opt_l) < 1e-6, f"length A* suboptimal: {plan_l.total_length_m} vs {opt_l}"

    # Degree-2 bend (NO side branch) must NOT emit a junction turn (kills M25)
    bend = {
        "nodes": {"A": [0.0, 0.0], "B": [40.0, 0.0], "C": [40.0, 40.0]},
        "edges": [{"src": "A", "dst": "B"}, {"src": "B", "dst": "C"}],
    }
    gb = NavGraph.from_payload(bend)
    rb = PinRouter(gb, PinRouterConfig(weight_mode="length"))
    trb = RouteTracker(rb, origin_xy=(0.0, 0.0), destination_xy=(40.0, 40.0))
    pb = trb.update(20.0, 0.0, 0.0)
    assert pb.intent == {"turn": "none", "next_jct_m": None}, f"degree-2 bend emitted turn: {pb.intent}"

    # snap_point nearest_node half check (kills M32)
    s_lo = rb.snap_point((8.0, 0.0))
    s_hi = rb.snap_point((32.0, 0.0))
    assert s_lo.nearest_node == "A" and s_hi.nearest_node == "B"

    # remaining_m strictly decreases along route (kills M33)
    pb2 = trb.update(35.0, 0.0, 0.0)
    assert pb2.remaining_m < pb.remaining_m - 10.0
    print("PASS test_astar_optimality_vs_dijkstra_and_minor_invariants")



def test_r2_linker_arrival_and_yaw_guards() -> None:
    """Regression tests pinning every Pass A/B/C, arrival, and yaw-projection guard."""
    from python.nav.pin_router import NavGraph, PinRouter, PinRouterConfig, PinRouterError, RouteTracker

    # 1. N02: Pass A must NOT self-join a same-road figure-8 crossing
    fig8 = {
        "road_f8": {
            "drivability": 1.0,
            "oneWay": False,
            "nodes": [
                (0.0, 0.0, 0.0),
                (100.0, 100.0, 0.0),
                (100.0, 0.0, 0.0),
                (0.0, 100.0, 0.0),
            ],
        },
        "other_far": {
            "drivability": 1.0,
            "oneWay": False,
            "nodes": [(500.0, 500.0, 0.0), (550.0, 500.0, 0.0)],
        },
    }
    g_f8 = NavGraph.from_payload({"road_network": fig8}, junction_radius_m=2.0)
    assert len(g_f8.nodes) == 6, f"figure-8 self-crossing must not add split node: {len(g_f8.nodes)}"
    plan_f8 = PinRouter(g_f8).route((0.0, 0.0), (0.0, 100.0))
    assert plan_f8.total_length_m > 300.0, f"figure-8 took shortcut: {plan_f8.total_length_m}"

    # 2. N03: Pass A z-guard prevents even splitting an overpass (dz=6 > 3)
    overpass = {
        "lower": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 50.0, 0.0), (100.0, 50.0, 0.0)]},
        "upper": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 0.0, 6.0), (50.0, 100.0, 6.0)]},
    }
    g_op = NavGraph.from_payload({"road_network": overpass}, junction_radius_m=2.0)
    assert len(g_op.nodes) == 4, f"overpass must not gain split nodes: {len(g_op.nodes)}"

    # 3. N04: z-guard boundary is inclusive (|dz| == 3.0 connects)
    boundary_z = {
        "low": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 50.0, 0.0), (100.0, 50.0, 0.0)]},
        "mid": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 0.0, 3.0), (50.0, 100.0, 3.0)]},
    }
    g_bz = NavGraph.from_payload({"road_network": boundary_z}, junction_radius_m=2.0)
    plan_bz = PinRouter(g_bz).route((0.0, 50.0), (50.0, 100.0))
    assert abs(plan_bz.total_length_m - 100.0) < 1e-3

    # 4. N08: Pass A checks tb range (segment B's infinite line hits A, but B itself does not)
    non_hit = {
        "a": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 10.0, 0.0)]},
        "b": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 7.0, 0.0), (50.0, 9.0, 0.0)]},
    }
    g_nh = NavGraph.from_payload({"road_network": non_hit}, junction_radius_m=1.0)
    assert len(g_nh.nodes) == 4, f"non-overlapping segment B must not split A: {len(g_nh.nodes)}"
    try:
        PinRouter(g_nh).route((0.0, 0.0), (50.0, 9.0))
        raise AssertionError("expected disconnected PinRouterError")
    except PinRouterError:
        pass

    # 5. N10: Pass A interpolates z along sloped segment A (not stuck at az1)
    sloped_x = {
        "ramp": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 10.0)]},
        "deck": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, -50.0, 6.0), (50.0, 50.0, 6.0)]},
    }
    g_sx = NavGraph.from_payload({"road_network": sloped_x}, junction_radius_m=2.0)
    plan_sx = PinRouter(g_sx).route((0.0, 0.0), (50.0, 50.0))
    assert abs(plan_sx.total_length_m - 100.0) < 1e-3

    # 6. N12: Pass B z-guard blocks T-junction when |dz| = 5 > 3
    t_dz = {
        "main": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]},
        "side": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 1.0, 5.0), (50.0, 50.0, 5.0)]},
    }
    g_tdz = NavGraph.from_payload({"road_network": t_dz}, junction_radius_m=6.0)
    try:
        PinRouter(g_tdz).route((0.0, 0.0), (50.0, 50.0))
        raise AssertionError("Pass B must respect z-guard (dz=5)")
    except PinRouterError:
        pass

    # 7. N14: Pass B clamps t to [0, 1] (must not link along infinite line past segment end)
    past_end = {
        "main": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]},
        "side": {"drivability": 1.0, "oneWay": False, "nodes": [(20.0, 1.0, 0.0), (20.0, 50.0, 0.0)]},
    }
    g_pe = NavGraph.from_payload({"road_network": past_end}, junction_radius_m=5.0)
    try:
        PinRouter(g_pe).route((0.0, 0.0), (20.0, 50.0))
        raise AssertionError("Pass B must clamp projection t to [0, 1]")
    except PinRouterError:
        pass

    # 8. N18: Pass B spatial-hash reach scales with junction_radius_m > 10 m
    wide_gap = {
        "r1": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]},
        "r2": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 25.0, 0.0), (50.0, 80.0, 0.0)]},
    }
    g_wg = NavGraph.from_payload({"road_network": wide_gap}, junction_radius_m=30.0)
    plan_wg = PinRouter(g_wg).route((0.0, 0.0), (50.0, 80.0))
    assert abs(plan_wg.total_length_m - 130.0) < 1e-3

    # 9. N19: Pass B links an endpoint to EVERY distinct nearby road within radius (not just 1)
    multi_road = {
        "hub": {"drivability": 1.0, "oneWay": False, "nodes": [(-50.0, 0.0, 0.0), (0.0, 0.0, 0.0)]},
        "north": {"drivability": 1.0, "oneWay": False, "nodes": [(-50.0, 2.0, 0.0), (50.0, 2.0, 0.0)]},
        "south": {"drivability": 1.0, "oneWay": False, "nodes": [(-50.0, -4.0, 0.0), (50.0, -4.0, 0.0)]},
    }
    g_mr = NavGraph.from_payload({"road_network": multi_road}, junction_radius_m=5.0)
    plan_mr = PinRouter(g_mr).route((50.0, 2.0), (50.0, -4.0))
    assert abs(plan_mr.total_length_m - 106.0) < 1e-3

    # 10. N20: Pass C coincident merge respects z-guard (same XY, dz=5 must NOT merge)
    coinc_dz = {
        "low": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)]},
        "high": {"drivability": 1.0, "oneWay": False, "nodes": [(50.0, 0.0, 5.0), (100.0, 0.0, 5.0)]},
    }
    g_cdz = NavGraph.from_payload({"road_network": coinc_dz}, junction_radius_m=0.0)
    assert len(g_cdz.nodes) == 4
    try:
        PinRouter(g_cdz).route((0.0, 0.0), (100.0, 0.0))
        raise AssertionError("Pass C must not merge nodes with dz=5")
    except PinRouterError:
        pass

    # 11. N21: Pass C merge_eps stays at mm scale (0.5 m apart with radius=0 must NOT merge)
    half_m = {
        "r1": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)]},
        "r2": {"drivability": 1.0, "oneWay": False, "nodes": [(50.5, 0.0, 0.0), (100.0, 0.0, 0.0)]},
    }
    g_hm = NavGraph.from_payload({"road_network": half_m}, junction_radius_m=0.0)
    assert len(g_hm.nodes) == 4
    try:
        PinRouter(g_hm).route((0.0, 0.0), (100.0, 0.0))
        raise AssertionError("0.5 m gap must not merge at radius=0")
    except PinRouterError:
        pass

    # 12. N25: Pass C checks 3x3 neighbour cells (0.2 mm across a 1 mm cell boundary MUST merge)
    cell_cross = {
        "r1": {"drivability": 1.0, "oneWay": False, "nodes": [(-50.0, 0.0, 0.0), (-0.0001, 0.0, 0.0)]},
        "r2": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0001, 0.0, 0.0), (50.0, 0.0, 0.0)]},
    }
    g_cc = NavGraph.from_payload({"road_network": cell_cross}, junction_radius_m=0.0)
    assert len(g_cc.nodes) == 3, f"0.2 mm across cell boundary must merge: {len(g_cc.nodes)}"
    plan_cc = PinRouter(g_cc).route((-50.0, 0.0), (50.0, 0.0))
    assert abs(plan_cc.total_length_m - 100.0) < 0.01

    # 13. N27: Arrival requires on_route=True (off-route beside destination must NOT arrive)
    straight_g = NavGraph.from_payload(
        {"road_network": {"r": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]}}},
        junction_radius_m=2.0,
    )
    cfg_arr = PinRouterConfig(off_route_threshold_m=15.0, arrival_radius_m=30.0)
    r_off = PinRouter(straight_g, cfg_arr)
    tr_off = RouteTracker(r_off, (0.0, 0.0), (100.0, 0.0))
    st_off = tr_off.update(100.0, 25.0, 0.0)
    assert st_off.arrived is False and st_off.lateral_error_m > 15.0, f"off-route must not arrive: {st_off}"

    # 14 & 15. N28 & N30: Second arrival clause fires on a hook (remaining=18..20, dist_to_snapped<=10)
    # even when the raw destination pin is off-road (>10 m away from ego)
    hook_g = NavGraph.from_payload(
        {"road_network": {
            "h": {
                "drivability": 1.0,
                "oneWay": False,
                "nodes": [(0.0, 0.0, 0.0), (0.0, 13.0, 0.0), (6.0, 13.0, 0.0), (6.0, 6.0, 0.0)],
            }
        }},
        junction_radius_m=2.0,
    )
    cfg_hook = PinRouterConfig(off_route_threshold_m=15.0, arrival_radius_m=10.0)
    # Raw pin (6, -6) snaps to (6, 6); ego at (0, 6) has remaining=20.0, dist_to_snapped=6.0<=10, dist_to_raw=13.4>10
    r_hook = PinRouter(hook_g, cfg_hook)
    tr_hook = RouteTracker(r_hook, (0.0, 0.0), (12.0, 6.0))
    st_hook = tr_hook.update(0.0, 6.0, math.pi / 2.0)
    assert st_hook.lateral_error_m <= 15.0
    assert 15.0 <= st_hook.remaining_m <= 20.5, f"unexpected remaining: {st_hook.remaining_m}"
    assert st_hook.arrived is True, f"second arrival clause must fire via snapped_dest: {st_hook}"

    # 16. N36: Yaw disambiguation wraps angles outside [-pi, pi] (3*pi and -pi)
    par_g = NavGraph.from_payload(
        {"road_network": {
            "out": {"drivability": 1.0, "oneWay": True, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]},
            "turn": {"drivability": 1.0, "oneWay": True, "nodes": [(100.0, 0.0, 0.0), (100.0, 2.0, 0.0)]},
            "ret": {"drivability": 1.0, "oneWay": True, "nodes": [(100.0, 2.0, 0.0), (0.0, 2.0, 0.0)]},
        }},
        junction_radius_m=0.0,
    )
    r_yaw = PinRouter(par_g, PinRouterConfig(off_route_threshold_m=15.0))
    tr_yaw = RouteTracker(r_yaw, (0.0, 0.0), (0.0, 2.0))
    for wrapped_yaw in (3.0 * math.pi, -math.pi):
        st_w = tr_yaw.update(50.0, 1.0, wrapped_yaw)
        assert st_w.traveled_m > 120.0, f"wrapped yaw {wrapped_yaw} picked wrong leg: {st_w.traveled_m}"

    # 17. N38: Yaw alignment must NOT override a nearby leg with a far aligned leg (> off_route_threshold_m)
    wide_u = NavGraph.from_payload(
        {"road_network": {
            "out": {"drivability": 1.0, "oneWay": True, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]},
            "turn": {"drivability": 1.0, "oneWay": True, "nodes": [(100.0, 0.0, 0.0), (100.0, 50.0, 0.0)]},
            "ret": {"drivability": 1.0, "oneWay": True, "nodes": [(100.0, 50.0, 0.0), (0.0, 50.0, 0.0)]},
        }},
        junction_radius_m=2.0,
    )
    r_wu = PinRouter(wide_u, PinRouterConfig(off_route_threshold_m=15.0))
    tr_wu = RouteTracker(r_wu, (0.0, 0.0), (0.0, 50.0))
    st_wu = tr_wu.update(50.0, 0.0, math.pi)
    assert st_wu.lateral_error_m < 1.0 and st_wu.traveled_m < 60.0, f"far aligned leg overrode nearby leg: {st_wu}"


    # 18. M33 (post-reroute site): on a rerouted tick where traveled_m > 0, remaining_m == total_length_m - traveled_m
    reroute_g = NavGraph.from_payload(
        {"road_network": {
            "south": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)]},
            "north": {"drivability": 1.0, "oneWay": False, "nodes": [(0.0, 30.0, 0.0), (40.0, 30.0, 0.0), (40.0, 80.0, 0.0)]},
            "east": {"drivability": 1.0, "oneWay": False, "nodes": [(100.0, 0.0, 0.0), (100.0, 80.0, 0.0), (40.0, 80.0, 0.0)]},
        }},
        junction_radius_m=2.0,
    )
    r_rr = PinRouter(reroute_g, PinRouterConfig(off_route_threshold_m=15.0))
    tr_rr = RouteTracker(r_rr, (0.0, 0.0), (40.0, 80.0))
    st_rr = tr_rr.update(31.0, 39.0, math.pi * 0.65)
    assert st_rr.rerouted is True
    assert st_rr.traveled_m > 5.0, f"expected traveled_m > 5 after reroute, got {st_rr.traveled_m}"
    expected_rem = max(0.0, tr_rr.active_plan.total_length_m - st_rr.traveled_m)
    assert abs(st_rr.remaining_m - expected_rem) < 1e-6, (
        f"post-reroute remaining_m mismatch: got {st_rr.remaining_m}, expected {expected_rem}"
    )

    print("PASS test_r2_linker_arrival_and_yaw_guards")

def main() -> int:
    tests = [
        test_input_validation_and_error_handling,
        test_beamng_road_network_flags_and_junction_linking,
        test_weighting_oneway_loops_and_same_edge_routing,
        test_offroad_snap_and_disconnected_island_rejection,
        test_live_route_tracker_intent_reroute_and_arrival,
        test_real_beamng_gridmap_v2_end_to_end,
        test_default_off_live_adapter_and_rss_budget,
        test_physical_junctions_and_gridmap_connectivity,
        test_arrival_progress_and_yaw_disambiguation,
        test_astar_optimality_vs_dijkstra_and_minor_invariants,
        test_r2_linker_arrival_and_yaw_guards,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} Universal Pin Router tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
