#!/usr/bin/env python3
"""Scenario adapter (GVDP-30 round 3): plan from a generated scenario, executed on a fake beamngpy client.

Offline, stdlib + the repo only. No BeamNG, no beamngpy, no GPU. Live execution stays UNPROVEN.

    py -3 scripts/test_scenario_adapter.py
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MAPS = ("west_coast_usa", "italy", "east_coast_usa", "small_island")
TOL_M = 0.5  # A3: fake-client track vs the offline kinematic reference
SAMPLE_S = 0.1


def _scenarios(per_family: int = 12):
    """Generated scenarios, at least ``per_family`` of each family."""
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


def _run_sampled(plan, dt=SAMPLE_S):
    """Run the plan on a FakeBeamNG, sampling every ``dt`` s: yields (t, fake) after each step."""
    from python.collect.scenario_adapter import FakeBeamNG

    fake = FakeBeamNG()
    for s in plan["spawns"]:
        fake.spawn(s["vehicle"], s["pos"], s["rot_quat"])
    events = list(plan["events"])
    t = 0.0
    end = float(plan["duration_s"])

    def fire():
        while events and events[0]["t"] <= t + 1e-9:
            e = events.pop(0)
            if e["op"] == "lua":
                fake.queue_lua_command(e["vehicle"], e["command"])
            else:
                fake.set_line(e["vehicle"], e["line"], e["cling"])

    fire()
    yield 0.0, fake
    while t < end - 1e-9:
        step = min(dt, end - t)
        if events and events[0]["t"] > t + 1e-9:
            step = min(step, events[0]["t"] - t)
        fake.advance(step)
        t += step
        fire()
        yield t, fake


def _from_world(pose, p):
    x, y, _, h = pose
    dx, dy = p[0] - x, p[1] - y
    return dx * math.cos(h) + dy * math.sin(h), dx * math.sin(h) - dy * math.cos(h)


def check_plan_deterministic_and_json() -> None:
    from python.collect.scenario_adapter import scenario_plan

    pose = (12.0, -7.5, 1.0, 0.9)
    for sc in _scenarios(3):
        a, b = scenario_plan(sc, pose), scenario_plan(copy.deepcopy(sc), tuple(pose))
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "plan is not deterministic"
        assert json.loads(json.dumps(a)) == json.loads(json.dumps(a))
        doc = {"kind": "gvd_scenario", "schema": 1, "scenario": sc}
        assert scenario_plan(doc, pose) == a, "scenario.json doc and bare scenario give different plans"
        assert a["kind"] == "gvd_scenario_plan" and a["live"] == "UNPROVEN"
    print("plan: deterministic, JSON-able, same for a scenario.json doc")


def check_plan_refuses_bad_input() -> None:
    from python.collect.scenario_adapter import PlanError, scenario_plan

    sc = _scenarios(1)[0]
    bad_sc = copy.deepcopy(sc)
    bad_sc["actors"][0]["s0_m"] = 1e6
    # structurally valid but breaks a geometry ruling: refused only because the plan validates with geometry=True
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

    # heading 0 (+x): s ahead = +x, d right = -y
    assert all(abs(a - b) < 1e-9 for a, b in zip(to_world((10.0, 5.0, 2.0, 0.0), 3.0, 4.0), (13.0, 1.0, 2.0)))
    # heading pi/2 (+y): s ahead = +y, d right = +x
    assert all(abs(a - b) < 1e-9 for a, b in zip(to_world((0.0, 0.0, 0.0, math.pi / 2), 3.0, 4.0), (4.0, 3.0, 0.0)))
    pose = (100.0, -50.0, 3.0, 0.7)
    for sc in _scenarios(3):
        plan = scenario_plan(sc, pose)
        ego = next(s for s in plan["spawns"] if s["vehicle"] == EGO_NAME)
        assert all(abs(a - b) < 1e-6 for a, b in zip(ego["pos"], pose[:3])), ego
        a = sc["actors"][0]
        act = next(s for s in plan["spawns"] if s["vehicle"] == ACTOR_NAME)
        s0, d0 = float(a["s0_m"]), int(a["side"]) * float(a["d0_m"])
        want = to_world(pose, s0, d0)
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
            for t, fake in _run_sampled(plan):
                s_a, d_a, _ = actor_track(sc["actors"][0], t)
                gs, gd = _from_world(pose, fake.position(ACTOR_NAME))
                es, _ = _from_world(pose, fake.position(EGO_NAME))
                err = max(math.hypot(gs - s_a, gd - d_a), abs(es - ego_position(sc["ego"], t)))
                worst[sc["family"]] = max(worst.get(sc["family"], 0.0), err)
    for fam, err in sorted(worst.items()):
        assert err <= TOL_M, f"{fam}: fake client is {err:.3f} m off the kinematic reference (> {TOL_M} m)"
    print("fake client tracks actor_track / ego_position within " + ", ".join(f"{f} {e:.3f} m" for f, e in sorted(worst.items())))


def check_one_set_line_and_stalled_holds() -> None:
    from python.collect.scenario_adapter import ACTOR_NAME, FakeBeamNG, execute_plan, scenario_plan

    seen = set()
    for sc in _scenarios(6):
        plan = scenario_plan(sc, (0.0, 0.0, 0.0, 0.3))
        fake = FakeBeamNG()
        execute_plan(plan, fake)
        lines = [c for c in fake.calls if c[0] == "set_line" and c[1] == ACTOR_NAME]
        stops = [c for c in fake.calls if c[0] == "lua" and c[1] == ACTOR_NAME and c[2] == 'ai.setMode("stop")']
        seen.add(sc["family"])
        if sc["actors"][0]["maneuver"] == "hold":
            assert not lines and len(stops) == 1, (lines, stops)
            spawn = next(s for s in plan["spawns"] if s["vehicle"] == ACTOR_NAME)
            assert math.dist(fake.position(ACTOR_NAME), spawn["pos"]) < 1e-9, "stalled car moved"
        else:
            assert len(lines) == 1 and not stops, (sc["family"], len(lines), stops)
            assert lines[0][3] is (sc["actors"][0]["maneuver"] != "cross"), "cling flag"
            ts = [n["t"] for n in lines[0][2]]
            odd = scenario_plan(sc, (0.0, 0.0, 0.0, 0.3), step_s=0.3)  # step off the 0.5 s grid: marks must be added
            ts_odd = [n["t"] for e in odd["events"] if e["op"] == "set_line" for n in e["line"]]
            assert ts[0] == 0.0 and abs(ts[-1] - sc["duration_s"]) < 1e-9 and ts == sorted(ts)
            a = sc["actors"][0]
            for mark in (float(a["trigger_t_s"]), float(a["trigger_t_s"]) + float(a["maneuver_s"])):
                if 0.0 < mark < sc["duration_s"]:
                    assert any(abs(x - mark) < 1e-6 for x in ts), f"{sc['family']}: maneuver time {mark} is not a set_line node"
                    assert any(abs(x - mark) < 1e-6 for x in ts_odd), f"{sc['family']}: maneuver time {mark} missing at step 0.3 s"
    assert len(seen) == 4
    print("actors: one set_line per moving actor (cross not clung); stalled car stopped and never moves")


def check_execute_order_mapping_and_errors() -> None:
    from python.collect.scenario_adapter import EGO_NAME, FakeBeamNG, PlanError, execute_plan, scenario_plan

    sc = next(s for s in _scenarios(3) if s["ego"]["speed0_mps"] != s["ego"]["speed1_mps"])
    plan = scenario_plan(sc, (0.0, 0.0, 0.0, 0.0))
    fake = FakeBeamNG()
    execute_plan(plan, fake, {EGO_NAME: "ego_car", "scenario_actor_0": "traffic_7"})
    names = {c[1] for c in fake.calls if c[0] != "advance"}
    assert names == {"ego_car", "traffic_7"}, names
    assert abs(fake.time - sc["duration_s"]) < 1e-9, fake.time
    # same-t events keep plan order: spawns first, then events in plan order
    ops = [c[0] for c in fake.calls]
    assert ops[:2] == ["spawn", "spawn"], ops[:3]
    partial = FakeBeamNG()
    try:
        execute_plan(plan, partial, {EGO_NAME: "ego_car"})
    except KeyError:
        pass
    else:
        raise AssertionError("missing vehicle mapping accepted")
    assert not partial.calls, f"missing mapping raised only after sending {partial.calls}"
    untouched = FakeBeamNG()
    try:
        execute_plan({"kind": "other"}, untouched)
    except PlanError:
        pass
    else:
        raise AssertionError("non-plan accepted")
    assert not untouched.calls

    class Broken(FakeBeamNG):
        def set_line(self, *a, **k):
            raise RuntimeError("client down")

    try:
        execute_plan(plan, Broken())
    except RuntimeError as exc:
        assert "client down" in str(exc)
    else:
        if any(e["op"] == "set_line" for e in plan["events"]):
            raise AssertionError("client error swallowed")
    print("execute: vehicle mapping, time order, unknown names / non-plan refused, client errors propagate")


def check_adapter_is_stdlib_only_and_not_wired() -> None:
    import ast

    src = (ROOT / "python" / "collect" / "scenario_adapter.py").read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert "beamngpy" not in mods and mods <= {"__future__", "math", "re", "typing", "python"}, mods
    for f in ("python/collect/clip_mode.py", "scripts/collect_clips.py", "scripts/collect_scene_lanes.py"):
        assert "scenario_adapter" not in (ROOT / f).read_text(encoding="utf-8"), f"{f} imports the adapter (not in this slice)"
    print("adapter: stdlib only, no beamngpy import, not wired into the recorder or collector")


def main() -> None:
    check_plan_deterministic_and_json()
    check_plan_refuses_bad_input()
    check_frame_mapping()
    check_fake_tracks_reference()
    check_one_set_line_and_stalled_holds()
    check_execute_order_mapping_and_errors()
    check_adapter_is_stdlib_only_and_not_wired()
    print("test_scenario_adapter: OK")


if __name__ == "__main__":
    main()
