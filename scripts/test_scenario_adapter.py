#!/usr/bin/env python3
"""Scenario adapter (GVDP-30 rounds 3-4): plan from a generated scenario, executed through the beamngpy API shape.

Offline, stdlib + the repo only. No BeamNG, no GPU. Live execution stays UNPROVEN. beamngpy is optional: the
signature test compares FakeBeamNG with the pinned snapshot always, and the snapshot with live beamngpy when it
is importable (system python3 on the box has beamngpy 1.36; CI and venv312 do not).

    py -3 scripts/test_scenario_adapter.py
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MAPS = ("west_coast_usa", "italy", "east_coast_usa", "small_island")
TOL_M = 0.5  # fake-client track vs the offline kinematic reference
SAMPLE_S = 0.1
SNAPSHOT = ROOT / "scripts" / "beamngpy_signatures_1_36.json"


def _scenarios(per_family: int = 12):
    from python.collect.scenario_gen import FAMILIES, ScenarioGenerator

    out = {f: [] for f in FAMILIES}
    seed = 0
    while min(len(v) for v in out.values()) < per_family:
        g = ScenarioGenerator(seed, MAPS)
        for i in range(6):
            sc = g.draw(i)
            if len(out[sc["family"]]) < per_family:
                out[sc["family"]].append(sc)
        seed += 1
    return [sc for f in FAMILIES for sc in out[f]]


def _independent(seed: int, index: int):
    """A scenario from a freshly built generator (no shared state with other calls)."""
    from python.collect.scenario_gen import ScenarioGenerator

    return ScenarioGenerator(seed, tuple(MAPS)).draw(index)


def _vehicles():
    from python.collect.scenario_adapter import ACTOR_NAME, EGO_NAME, FakeVehicle

    return {EGO_NAME: FakeVehicle("ego_car"), ACTOR_NAME: FakeVehicle("traffic_7")}


def _apply(fake, vehicles, e):
    v = vehicles[e["vehicle"]]
    if e["op"] == "set_speed":
        v.ai.set_speed(e["speed"], mode=e["mode"])
    elif e["op"] == "set_mode":
        v.ai.set_mode(e["mode"])
    elif e["op"] == "set_script":
        v.ai.set_script(e["script"], cling=e["cling"])
    else:
        raise AssertionError(e["op"])


def _run_sampled(plan, dt=SAMPLE_S):
    """Run the plan on a FakeBeamNG through the beamngpy-shaped API, sampling about every ``dt`` s."""
    from python.collect.scenario_adapter import FakeBeamNG, steps_for

    fake = FakeBeamNG()
    vehicles = _vehicles()
    for s in plan["spawns"]:
        fake.vehicles.spawn(vehicles[s["vehicle"]], tuple(s["pos"]), tuple(s["rot_quat"]), safe_spawn=False)
    events = list(plan["events"])
    sps = fake.steps_per_second
    t = 0.0
    end = float(plan["duration_s"])

    def fire():
        while events and events[0]["t"] <= t + 1e-9:
            _apply(fake, vehicles, events.pop(0))

    fire()
    yield 0.0, fake, vehicles
    while t < end - 1e-9:
        target = min(t + dt, end)
        if events and t + 1e-9 < events[0]["t"] < target:
            target = events[0]["t"]
        count = steps_for(target - t, sps)
        if count <= 0:
            count = 1
        fake.control.step(count, wait=True)
        t += count / sps
        fire()
        yield t, fake, vehicles


def _from_world(pose, p):
    x, y, _, h = pose
    dx, dy = p[0] - x, p[1] - y
    return dx * math.cos(h) + dy * math.sin(h), dx * math.sin(h) - dy * math.cos(h)


def check_plan_deterministic_independent_builds() -> None:
    """Two independent builds from the same seed give equal plans; JSON round-trip equals the original (Skeptic nit #3)."""
    from python.collect.scenario_adapter import scenario_plan

    pose = (12.0, -7.5, 1.0, 0.9)
    for seed in range(12):
        for index in range(3):
            a = scenario_plan(_independent(seed, index), tuple(pose))
            b = scenario_plan(_independent(seed, index), tuple(pose))
            assert a is not b
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), (seed, index)
            assert json.loads(json.dumps(a)) == json.loads(json.dumps(b)), "JSON round-trip changed the plan"
    sc = _independent(3, 0)
    doc = {"kind": "gvd_scenario", "schema": 1, "scenario": sc}
    assert scenario_plan(doc, pose) == scenario_plan(_independent(3, 0), pose), "scenario.json doc differs"
    assert scenario_plan(sc, pose)["live"] == "UNPROVEN"
    print("plan: two independent builds from the same seed are equal; JSON round-trip equals the plan")


def check_plan_refuses_bad_input() -> None:
    from python.collect.scenario_adapter import PlanError, scenario_plan

    sc = _scenarios(1)[0]
    bad_sc = copy.deepcopy(sc)
    bad_sc["actors"][0]["s0_m"] = 1e6
    from python.collect import scenario_gen as sg
    geo_bad = None
    for cand in _scenarios(12):
        if cand["family"] == "cut_in":
            c = copy.deepcopy(cand)
            c["actors"][0].update(s0_m=10.0, speed0_mps=3.0, speed1_mps=2.0)
            if not sg.validate(c) and sg.validate(c, geometry=True):
                geo_bad = c
                break
    assert geo_bad is not None, "no structurally valid, geometry-invalid cut-in found"
    for bad in (bad_sc, geo_bad, None, {}, {"family": "cut_in"}):
        try:
            scenario_plan(bad, (0, 0, 0, 0))
        except PlanError:
            pass
        else:
            raise AssertionError(f"invalid scenario accepted: {bad!r}")
    for pose in ((0, 0, 0), (0, 0, 0, float("nan")), (0, 0, 0, "x"), None, (0, 0, True, 0)):
        try:
            scenario_plan(sc, pose)
        except PlanError:
            pass
        else:
            raise AssertionError(f"bad pose accepted: {pose!r}")
    for step in (0.0, 0.01, 6.0, float("inf"), "0.5"):
        try:
            scenario_plan(sc, (0, 0, 0, 0), step_s=step)
        except PlanError:
            pass
        else:
            raise AssertionError(f"bad step accepted: {step!r}")
    print("plan: invalid scenario, pose or step refused with PlanError")


def check_frame_mapping() -> None:
    from python.collect.scenario_adapter import ACTOR_NAME, EGO_NAME, scenario_plan, to_world

    assert all(abs(a - b) < 1e-9 for a, b in zip(to_world((10.0, 5.0, 2.0, 0.0), 3.0, 4.0), (13.0, 1.0, 2.0)))
    assert all(abs(a - b) < 1e-9 for a, b in zip(to_world((0.0, 0.0, 0.0, math.pi / 2), 3.0, 4.0), (4.0, 3.0, 0.0)))
    pose = (100.0, -50.0, 3.0, 0.7)
    for sc in _scenarios(3):
        plan = scenario_plan(sc, pose)
        ego = next(s for s in plan["spawns"] if s["vehicle"] == EGO_NAME)
        assert all(abs(a - b) < 1e-6 for a, b in zip(ego["pos"], pose[:3])), ego
        a = sc["actors"][0]
        act = next(s for s in plan["spawns"] if s["vehicle"] == ACTOR_NAME)
        want = to_world(pose, float(a["s0_m"]), int(a["side"]) * float(a["d0_m"]))
        assert math.dist(act["pos"], want) < 1e-5, (sc["family"], act["pos"], want)
        yaw = 2.0 * math.atan2(act["rot_quat"][2], act["rot_quat"][3])
        want_yaw = pose[3] + (int(a["side"]) * math.pi / 2.0 if a["maneuver"] == "cross" else 0.0)
        assert abs(math.sin(yaw - want_yaw)) < 1e-6 and math.cos(yaw - want_yaw) > 0, (sc["family"], yaw, want_yaw)
    print("frame: ego at the pose; actor at pose + s*forward + d*right; runner faces across the ego path")


def check_fake_tracks_reference() -> None:
    from python.collect.scenario_adapter import ACTOR_NAME, EGO_NAME, scenario_plan
    from python.collect.scenario_gen import actor_track, ego_position

    worst: dict[str, float] = {}
    for pose in ((0.0, 0.0, 0.0, 0.0), (100.0, -50.0, 3.0, 0.7), (-20.0, 8.0, 0.0, -2.4)):
        for sc in _scenarios(12):
            plan = scenario_plan(sc, pose)
            for t, fake, veh in _run_sampled(plan):
                s_a, d_a, _ = actor_track(sc["actors"][0], t)
                gs, gd = _from_world(pose, fake.position(veh[ACTOR_NAME]))
                es, _ = _from_world(pose, fake.position(veh[EGO_NAME]))
                err = max(math.hypot(gs - s_a, gd - d_a), abs(es - ego_position(sc["ego"], t)))
                worst[sc["family"]] = max(worst.get(sc["family"], 0.0), err)
    for fam, err in sorted(worst.items()):
        assert err <= TOL_M, f"{fam}: fake client is {err:.3f} m off the kinematic reference (> {TOL_M} m)"
    print("fake beamngpy tracks actor_track / ego_position within " + ", ".join(f"{f} {e:.3f} m" for f, e in sorted(worst.items())))


def check_script_timing_and_stalled_holds() -> None:
    from python.collect.scenario_adapter import ACTOR_NAME, FakeBeamNG, execute_plan, scenario_plan

    for sc in _scenarios(6):
        plan = scenario_plan(sc, (0.0, 0.0, 0.0, 0.3))
        fake = FakeBeamNG()
        veh = _vehicles()
        execute_plan(plan, fake, veh)
        scripts = [c for c in fake.calls if c[0] == "ai.set_script" and c[1] == veh[ACTOR_NAME].vid]
        stops = [c for c in fake.calls if c[0] == "ai.set_mode" and c[1] == veh[ACTOR_NAME].vid and c[2] == "stopping"]
        assert not [c for c in fake.calls if c[0] == "ai.set_line"], "plan used set_line"
        a = sc["actors"][0]
        if a["maneuver"] == "hold":
            assert not scripts and len(stops) == 1, (scripts, stops)
            spawn = next(s for s in plan["spawns"] if s["vehicle"] == ACTOR_NAME)
            assert math.dist(fake.position(veh[ACTOR_NAME]), spawn["pos"]) < 1e-9, "stalled car moved"
            continue
        assert len(scripts) == 1 and not stops, (sc["family"], len(scripts), stops)
        assert scripts[0][3] is (a["maneuver"] != "cross"), "cling flag"
        nodes = scripts[0][2]
        assert len(nodes) >= 3
        assert all(set(n) == {"x", "y", "z", "t"} for n in nodes), "script nodes must be x, y, z, t"
        ts = [n["t"] for n in nodes]
        assert ts[0] == 0.0 and ts == sorted(ts) and ts[-1] >= sc["duration_s"] - 1e-9
        odd = scenario_plan(sc, (0.0, 0.0, 0.0, 0.3), step_s=0.3)
        ts_odd = [n["t"] for e in odd["events"] if e["op"] == "set_script" for n in e["script"]]
        for mark in (float(a["trigger_t_s"]), float(a["trigger_t_s"]) + float(a["maneuver_s"])):
            if 0.0 < mark < sc["duration_s"]:
                assert any(abs(x - mark) < 1e-6 for x in ts), f"{sc['family']}: maneuver time {mark} is not a script node"
                assert any(abs(x - mark) < 1e-6 for x in ts_odd), f"{sc['family']}: maneuver time {mark} missing at step 0.3 s"
    print("actors: one set_script per moving actor with x,y,z,t nodes (cross not clung); stalled car stopped; no set_line")


def check_execute_uses_beamngpy_calls_steps_and_errors() -> None:
    from python.collect.scenario_adapter import EGO_NAME, FakeBeamNG, PlanError, execute_plan, scenario_plan

    sc = next(s for s in _scenarios(3) if s["ego"]["speed0_mps"] != s["ego"]["speed1_mps"])
    plan = scenario_plan(sc, (0.0, 0.0, 0.0, 0.0))
    fake = FakeBeamNG()
    veh = _vehicles()
    execute_plan(plan, fake, veh)
    spawns = [c for c in fake.calls if c[0] == "vehicles.spawn"]
    assert [c[1] for c in spawns] == ["ego_car", "traffic_7"] and all(c[4] is False for c in spawns), spawns
    assert fake.calls[0][0] == "vehicles.spawn" and fake.calls[1][0] == "vehicles.spawn"
    steps = sum(c[1] for c in fake.calls if c[0] == "control.step")
    assert steps == round(sc["duration_s"] * fake.steps_per_second), (steps, sc["duration_s"])
    assert abs(fake.time - sc["duration_s"]) < 1e-9
    ego_speeds = [c for c in fake.calls if c[0] == "ai.set_speed" and c[1] == "ego_car"]
    assert ego_speeds and all(c[3] == "set" for c in ego_speeds)
    partial = FakeBeamNG()
    try:
        execute_plan(plan, partial, {EGO_NAME: veh[EGO_NAME]})
    except KeyError:
        pass
    else:
        raise AssertionError("missing vehicle accepted")
    assert not partial.calls, f"missing vehicle raised only after sending {partial.calls}"
    untouched = FakeBeamNG()
    try:
        execute_plan({"kind": "other"}, untouched, veh)
    except PlanError:
        pass
    else:
        raise AssertionError("non-plan accepted")
    assert not untouched.calls
    for bad in (0, -5, 1.5, True):
        try:
            execute_plan(plan, FakeBeamNG(), _vehicles(), steps_per_second=bad)
        except PlanError:
            pass
        else:
            raise AssertionError(f"steps_per_second {bad!r} accepted")

    class BrokenAI:
        def __init__(self, ai):
            self._ai = ai

        def __getattr__(self, name):
            if name == "set_script":
                def boom(*a, **k):
                    raise RuntimeError("client down")
                return boom
            return getattr(self._ai, name)

    broken = _vehicles()
    if any(e["op"] == "set_script" for e in plan["events"]):
        broken["scenario_actor_0"].ai = BrokenAI(broken["scenario_actor_0"].ai)
        try:
            execute_plan(plan, FakeBeamNG(), broken)
        except RuntimeError as exc:
            assert "client down" in str(exc)
        else:
            raise AssertionError("client error swallowed")
    assert all(c[2] is True for c in fake.calls if c[0] == "control.step"), "control.step must wait"
    from python.collect.scenario_adapter import steps_for
    assert steps_for(0.51, 60) == 31 and steps_for(0.125, 60) == 8, (steps_for(0.51, 60), steps_for(0.125, 60))
    # a script started after t=0 is timed from the call, not from clip start
    late = FakeBeamNG()
    lv = ad_vehicle = __import__("python.collect.scenario_adapter", fromlist=["FakeVehicle"]).FakeVehicle("late")
    late.vehicles.spawn(lv, (0.0, 0.0, 0.0))
    late.control.step(120, wait=True)  # 2 s
    lv.ai.set_script([{"x": 0.0, "y": 0.0, "z": 0.0, "t": 0.0}, {"x": 10.0, "y": 0.0, "z": 0.0, "t": 1.0},
                      {"x": 20.0, "y": 0.0, "z": 0.0, "t": 2.0}])
    late.control.step(60, wait=True)  # 1 s after the call -> x = 10
    assert abs(late.position(lv)[0] - 10.0) < 1e-9, late.position(lv)
    for sc2 in _scenarios(6):
        if sc2["actors"][0]["maneuver"] == "hold":
            f2 = FakeBeamNG()
            v2 = _vehicles()
            execute_plan(scenario_plan(sc2, (0.0, 0.0, 0.0, 0.0)), f2, v2)
            assert v2["scenario_actor_0"].state["stopped"] is True, "stalled car not put in stopping mode"
            break
    print("execute: bng.vehicles.spawn / vehicle.ai.* / control.step counts; missing vehicle, bad sps refused; errors propagate")


def _shape(sig: inspect.Signature) -> list[tuple[str, str, bool]]:
    """(name, kind, has_default) per parameter; annotations ignored (they differ between quoted and real types)."""
    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        params = params[1:]  # snapshot/live signatures are unbound; fake methods are bound
    return [(p.name, p.kind.name, p.default is not inspect.Parameter.empty,
             repr(p.default) if p.default is not inspect.Parameter.empty else None) for p in params]


def _parse(sig_text: str) -> inspect.Signature:
    ns: dict = {}
    exec(f"def _f{sig_text}: pass", {"List": list, "Dict": dict, "Float3": tuple, "Quat": tuple, "Vehicle": object,
                                     "StrDict": dict}, ns)
    return inspect.signature(ns["_f"])


def check_fake_signatures_match_beamngpy() -> None:
    from python.collect import scenario_adapter as ad

    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    pinned = {k: _shape(_parse(v["signature"])) for k, v in snap["signatures"].items()}
    fake = ad.FakeBeamNG()
    veh = ad.FakeVehicle("v")
    ours = {
        "VehiclesApi.spawn": fake.vehicles.spawn,
        "AIApi.set_line": veh.ai.set_line,
        "AIApi.set_script": veh.ai.set_script,
        "AIApi.set_speed": veh.ai.set_speed,
        "AIApi.set_mode": veh.ai.set_mode,
        "ControlApi.step": fake.control.step,
        "Vehicle.queue_lua_command": veh.queue_lua_command,
    }
    assert set(ours) == set(pinned), (sorted(ours), sorted(pinned))
    for key, fn in ours.items():
        got = _shape(inspect.signature(fn))
        assert got == pinned[key], f"{key}: fake {got} != beamngpy {pinned[key]} (snapshot {snap['signatures'][key]['source']})"
    try:
        import beamngpy  # noqa: F401
    except ImportError:
        print(f"signatures: fake matches pinned beamngpy {snap['beamngpy_version']} snapshot; live beamngpy not importable here (SKIP live check)")
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from beamngpy_signature_snapshot import live_signatures

    live = live_signatures()
    for key in pinned:
        assert _shape(_parse(live[key]["signature"])) == pinned[key], f"{key}: live beamngpy {live[key]} != snapshot"
    print(f"signatures: fake matches snapshot; snapshot matches live beamngpy {getattr(beamngpy, '__version__', '?')} ({len(pinned)} calls)")


def check_adapter_is_stdlib_only_and_not_wired() -> None:
    import ast

    src = (ROOT / "python" / "collect" / "scenario_adapter.py").read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert "beamngpy" not in mods and mods <= {"__future__", "math", "typing", "python"}, mods
    for f in ("python/collect/clip_mode.py", "scripts/collect_clips.py", "scripts/collect_scene_lanes.py"):
        assert "scenario_adapter" not in (ROOT / f).read_text(encoding="utf-8"), f"{f} imports the adapter"
    print("adapter: stdlib only, no beamngpy import, not wired into the recorder or collector")


def main() -> None:
    check_plan_deterministic_independent_builds()
    check_plan_refuses_bad_input()
    check_frame_mapping()
    check_fake_signatures_match_beamngpy()
    check_fake_tracks_reference()
    check_script_timing_and_stalled_holds()
    check_execute_uses_beamngpy_calls_steps_and_errors()
    check_adapter_is_stdlib_only_and_not_wired()
    print("test_scenario_adapter: OK")


if __name__ == "__main__":
    main()
