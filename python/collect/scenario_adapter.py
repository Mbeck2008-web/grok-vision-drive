"""Scenario adapter (GVDP-30 rounds 3-4): a generated scenario -> beamngpy spawn and AI calls, offline-testable.

Turns one scenario from ``scenario_gen`` into a pure, JSON-able plan (``scenario_plan``) and applies that plan
through the real beamngpy 1.36 API shape (``execute_plan``): ``bng.vehicles.spawn(vehicle, pos, rot_quat, ...)``,
``vehicle.ai.set_script(script, cling)``, ``vehicle.ai.set_speed(speed, mode)``, ``vehicle.ai.set_mode(mode)`` and
``bng.control.step(count, wait)``. ``FakeBeamNG`` mirrors that object graph and those signatures; nothing here
imports beamngpy or touches game files.

Actor timing is carried by ``ai.set_script`` nodes (``x``, ``y``, ``z``, ``t``); ``ai.set_line`` is not used.

Frames: the plan is built in the road frame of the ego start (s ahead, d right-positive, as ``actor_track``),
then mapped to world with the ego start pose ``(x, y, z, heading_rad)`` (heading = travel direction, 0 = +x,
counter-clockwise): forward = (cos h, sin h), right = (sin h, -cos h).

Not wired into the recorder or the collector. Live execution in BeamNG is UNPROVEN (IQU45 offline).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

from python.collect import scenario_gen as sg

PLAN_KIND = "gvd_scenario_plan"
PLAN_STEP_S = 0.5  # spacing of the script nodes along the actor track
DEFAULT_STEPS_PER_SECOND = 60  # collector --step-fps default: control.step count = seconds * steps_per_second
MIN_SCRIPT_NODES = 3  # beamngpy AIApi.set_script raises below 3 nodes
EGO_NAME = "ego"
ACTOR_NAME = "scenario_actor_0"


class PlanError(ValueError):
    """The scenario, pose or step cannot be turned into a plan."""


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _unwrap(scenario: Any) -> Any:
    if isinstance(scenario, Mapping) and scenario.get("kind") == "gvd_scenario" and "scenario" in scenario:
        return scenario["scenario"]
    return scenario


def _frame(pose: Any) -> tuple[float, float, float, float]:
    if not isinstance(pose, (list, tuple)) or len(pose) != 4 or not all(_finite(v) for v in pose):
        raise PlanError(f"ego_pose must be (x, y, z, heading_rad) of finite numbers, got {pose!r}")
    return tuple(float(v) for v in pose)  # type: ignore[return-value]


def to_world(pose: tuple[float, float, float, float], s: float, d: float) -> tuple[float, float, float]:
    """Road-frame (s, d) -> world (x, y, z) from the ego start pose."""
    x, y, z, h = pose
    return (x + s * math.cos(h) + d * math.sin(h), y + s * math.sin(h) - d * math.cos(h), z)


def _quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def _r(v: float) -> float:
    return round(float(v), 6)


def _actor_times(actor: Mapping[str, Any], duration: float, step: float) -> list[float]:
    times = {0.0, duration}
    k = 1
    while k * step < duration:
        times.add(_r(k * step))
        k += 1
    t0, t1 = float(actor["trigger_t_s"]), float(actor["trigger_t_s"]) + float(actor["maneuver_s"])
    for t in (t0, t1):
        if 0.0 < t < duration:
            times.add(_r(t))
    return sorted(times)


def ego_speed_at(ego: Mapping[str, Any], t: float) -> float:
    """The ego speed profile: speed0 until speed_change_t_s, linear over EGO_RAMP_S, then speed1."""
    v0, v1, tc = float(ego["speed0_mps"]), float(ego["speed1_mps"]), float(ego["speed_change_t_s"])
    if t <= tc:
        return v0
    u = min(t - tc, sg.EGO_RAMP_S)
    return v0 + (v1 - v0) * u / sg.EGO_RAMP_S


def scenario_plan(scenario: Any, ego_pose: Any, *, step_s: float = PLAN_STEP_S) -> dict[str, Any]:
    """The spawn + AI plan for ``scenario`` (a scenario dict or a ``scenario.json`` doc). Pure."""
    scenario = _unwrap(scenario)
    problems = sg.validate(scenario, geometry=True)
    if problems:
        raise PlanError(f"scenario is invalid: {problems}")
    pose = _frame(ego_pose)
    if not _finite(step_s) or not (0.05 <= float(step_s) <= 5.0):
        raise PlanError(f"step_s must be a finite number in 0.05..5.0, got {step_s!r}")
    step = float(step_s)
    h = pose[3]
    duration = float(scenario["duration_s"])
    ego = scenario["ego"]
    actor = scenario["actors"][0]

    s_a, d_a, v_a = sg.actor_track(actor, 0.0)
    cross = actor["maneuver"] == "cross"
    actor_yaw = h + int(actor["side"]) * math.pi / 2.0 if cross else h
    spawns = [
        {"vehicle": EGO_NAME, "t": 0.0, "pos": tuple(_r(c) for c in to_world(pose, 0.0, 0.0)), "rot_quat": _quat(h)},
        {"vehicle": ACTOR_NAME, "t": 0.0, "pos": tuple(_r(c) for c in to_world(pose, s_a, d_a)),
         "rot_quat": _quat(actor_yaw), "role": actor["role"]},
    ]

    events: list[dict[str, Any]] = []
    # ego speed profile
    v0, v1, tc = float(ego["speed0_mps"]), float(ego["speed1_mps"]), float(ego["speed_change_t_s"])
    events.append({"t": 0.0, "vehicle": EGO_NAME, "op": "set_speed", "speed": _r(v0), "mode": "set"})
    if v1 != v0 and tc < duration:
        # ai.setSpeed holds a speed, so the linear ramp is sent as steps: each step commands the mean speed of the
        # profile over that step, which covers the same distance as the ramp.
        marks = [tc]
        k = 1
        while tc + k * step < min(tc + sg.EGO_RAMP_S, duration):
            marks.append(tc + k * step)
            k += 1
        marks.append(min(tc + sg.EGO_RAMP_S, duration))
        for a, b in zip(marks, marks[1:]):
            mean_v = (sg.ego_position(ego, b) - sg.ego_position(ego, a)) / (b - a)
            events.append({"t": _r(a), "vehicle": EGO_NAME, "op": "set_speed", "speed": _r(mean_v), "mode": "set"})
        if tc + sg.EGO_RAMP_S < duration:
            events.append({"t": _r(tc + sg.EGO_RAMP_S), "vehicle": EGO_NAME, "op": "set_speed", "speed": _r(v1), "mode": "set"})

    # actor
    if actor["maneuver"] == "hold":
        events.append({"t": 0.0, "vehicle": ACTOR_NAME, "op": "set_mode", "mode": "stopping"})
    else:
        times = _actor_times(actor, duration, step)
        script = []
        for t in times:
            x, y, z = to_world(pose, *sg.actor_track(actor, t)[:2])
            script.append({"x": _r(x), "y": _r(y), "z": _r(z), "t": _r(t)})
        while len(script) < MIN_SCRIPT_NODES:  # set_script needs >= 3 nodes; repeat the last point
            script.append(dict(script[-1], t=_r(script[-1]["t"] + step)))
        events.append({"t": 0.0, "vehicle": ACTOR_NAME, "op": "set_script", "script": script, "cling": not cross})

    events.sort(key=lambda e: e["t"])  # stable: same-t events keep insertion order
    return {
        "kind": PLAN_KIND,
        "schema": sg.SCHEMA,
        "hash": sg.scenario_hash(scenario),
        "family": scenario["family"],
        "frame": "ego_start_road",
        "ego_pose": pose,
        "duration_s": duration,
        "step_s": step,
        "ego_route": {"route": ego["route"], "route_t_s": ego["route_t_s"], "status": "recorded_not_executed"},
        "spawns": spawns,
        "events": events,
        "live": "UNPROVEN",
    }


def steps_for(dt: float, steps_per_second: int = DEFAULT_STEPS_PER_SECOND) -> int:
    """Simulation steps for ``dt`` seconds at ``steps_per_second`` (``control.step`` takes a step count)."""
    if type(steps_per_second) is not int or steps_per_second <= 0:
        raise PlanError(f"steps_per_second must be a positive int, got {steps_per_second!r}")
    return int(round(float(dt) * steps_per_second))


def execute_plan(
    plan: Mapping[str, Any],
    bng: Any,
    vehicles: Mapping[str, Any],
    *,
    steps_per_second: int = DEFAULT_STEPS_PER_SECOND,
) -> list[dict[str, Any]]:
    """Apply ``plan`` through the beamngpy API: ``bng.vehicles.spawn``, ``vehicle.ai.*``, ``bng.control.step``.

    ``vehicles`` maps plan names (``ego``, ``scenario_actor_0``) to beamngpy ``Vehicle`` objects (or objects with
    the same ``.ai`` API). The simulation is assumed paused (deterministic stepping), as ``control.step`` requires.
    Returns the calls made. A missing vehicle raises KeyError before anything is sent.
    """
    if not isinstance(plan, Mapping) or plan.get("kind") != PLAN_KIND:
        raise PlanError("not a scenario plan")
    names = {s["vehicle"] for s in plan["spawns"]} | {e["vehicle"] for e in plan["events"]}
    missing = sorted(n for n in names if n not in vehicles)
    if missing:
        raise KeyError(f"no Vehicle for {missing}")
    steps_for(0.0, steps_per_second)
    calls: list[dict[str, Any]] = []
    for s in plan["spawns"]:
        bng.vehicles.spawn(vehicles[s["vehicle"]], tuple(s["pos"]), tuple(s["rot_quat"]), safe_spawn=False)
        calls.append({"op": "spawn", "vehicle": s["vehicle"]})
    now = 0.0
    for e in plan["events"]:
        t = float(e["t"])
        if t > now:
            count = steps_for(t - now, steps_per_second)
            if count > 0:
                bng.control.step(count, wait=True)
                calls.append({"op": "step", "count": count})
            now = t
        veh = vehicles[e["vehicle"]]
        if e["op"] == "set_speed":
            veh.ai.set_speed(float(e["speed"]), mode=e["mode"])
        elif e["op"] == "set_mode":
            veh.ai.set_mode(e["mode"])
        elif e["op"] == "set_script":
            veh.ai.set_script([dict(n) for n in e["script"]], cling=bool(e["cling"]))
        else:
            raise PlanError(f"unknown plan op {e['op']!r}")
        calls.append({"op": e["op"], "vehicle": e["vehicle"], "t": t})
    end = float(plan["duration_s"])
    if end > now:
        count = steps_for(end - now, steps_per_second)
        if count > 0:
            bng.control.step(count, wait=True)
            calls.append({"op": "step", "count": count})
    return calls


class FakeAIApi:
    """``vehicle.ai`` of a fake vehicle; signatures mirror beamngpy ``AIApi``."""

    def __init__(self, owner: "FakeBeamNG", vehicle: "FakeVehicle") -> None:
        self._owner = owner
        self._vehicle = vehicle

    def set_mode(self, mode: str) -> None:
        self._owner.calls.append(("ai.set_mode", self._vehicle.vid, mode))
        if mode == "stopping":
            self._vehicle.state["stopped"] = True
            self._vehicle.state["speed"] = 0.0

    def set_speed(self, speed: float, mode: str = "limit") -> None:
        self._owner.calls.append(("ai.set_speed", self._vehicle.vid, float(speed), mode))
        self._vehicle.state["speed"] = float(speed)
        self._vehicle.state["script"] = None
        self._vehicle.state["line"] = None

    def set_line(self, line: List[Dict[str, Any]], cling: bool = True) -> None:
        """Follows a polyline of ``pos``/``speed`` nodes (only those keys are read, as beamngpy documents)."""
        nodes = [{"pos": tuple(float(c) for c in n["pos"]), "speed": float(n["speed"])} for n in line]
        self._owner.calls.append(("ai.set_line", self._vehicle.vid, nodes, bool(cling)))
        st = self._vehicle.state
        st["line"], st["script"], st["seg"], st["seg_t"] = nodes, None, 0, 0.0
        if nodes:
            st["pos"] = nodes[0]["pos"]

    def set_script(self, script: List[Dict[str, float]], cling: bool = True) -> None:
        """Follows timestamped ``x, y, z, t`` nodes; ``t`` is relative to this call."""
        if len(script) < MIN_SCRIPT_NODES:
            raise ValueError("AI script must have at least 3 nodes.")
        nodes = [{"x": float(n["x"]), "y": float(n["y"]), "z": float(n["z"]), "t": float(n["t"])} for n in script]
        self._owner.calls.append(("ai.set_script", self._vehicle.vid, nodes, bool(cling)))
        st = self._vehicle.state
        st["script"], st["line"], st["script_t0"] = nodes, None, self._owner.time


class FakeVehicle:
    """Stand-in for ``beamngpy.Vehicle`` (``vid`` and ``.ai``)."""

    def __init__(self, vid: str, model: str = "etk800") -> None:
        self.vid = vid
        self.model = model
        self.state: dict[str, Any] = {"pos": (0.0, 0.0, 0.0), "yaw": 0.0, "speed": 0.0, "stopped": False,
                                      "line": None, "script": None, "seg": 0, "seg_t": 0.0, "spawned": False}
        self.ai = FakeAIApi(None, self)  # type: ignore[arg-type]

    def queue_lua_command(self, chunk: str, response: bool = False) -> dict[str, Any]:
        self.ai._owner.calls.append(("queue_lua_command", self.vid, chunk, bool(response)))
        return {}


class FakeVehiclesApi:
    """``bng.vehicles``; signature mirrors beamngpy ``VehiclesApi.spawn``."""

    def __init__(self, owner: "FakeBeamNG") -> None:
        self._owner = owner

    def spawn(
        self,
        vehicle: FakeVehicle,
        pos: tuple[float, float, float],
        rot_quat: tuple[float, float, float, float] = (0, 0, 0, 1),
        safe_spawn: bool = True,
        cling: bool | None = None,
        connect: bool = True,
    ) -> bool:
        if vehicle.vid in self._owner.spawned:
            return False
        if cling is not None:
            safe_spawn = bool(cling)
        rot = tuple(float(c) for c in rot_quat)
        vehicle.ai._owner = self._owner
        st = vehicle.state
        st["pos"] = tuple(float(c) for c in pos)
        st["yaw"] = 2.0 * math.atan2(rot[2], rot[3])
        st["spawned"] = True
        self._owner.spawned[vehicle.vid] = vehicle
        self._owner.calls.append(("vehicles.spawn", vehicle.vid, st["pos"], rot, bool(safe_spawn)))
        return True


class FakeControlApi:
    """``bng.control``; signature mirrors beamngpy ``ControlApi.step``."""

    def __init__(self, owner: "FakeBeamNG") -> None:
        self._owner = owner

    def step(self, count: int, wait: bool = True) -> None:
        if type(count) is not int or count < 0:
            raise ValueError(f"step count must be a non-negative int, got {count!r}")
        self._owner.calls.append(("control.step", count, bool(wait)))
        dt = count / self._owner.steps_per_second
        for v in self._owner.spawned.values():
            self._owner._move(v.state, dt, self._owner.time)
        self._owner.time += dt


class FakeBeamNG:
    """Offline stand-in for ``beamngpy.BeamNGpy`` with the same object graph and call signatures.

    Script followers are interpolated by node ``t``; line followers move node to node at the node ``speed``;
    otherwise a vehicle drives straight along its heading at its last ``set_speed``; ``set_mode("stopping")`` holds it.
    """

    def __init__(self, steps_per_second: int = DEFAULT_STEPS_PER_SECOND) -> None:
        self.steps_per_second = steps_per_second
        self.calls: list[tuple[Any, ...]] = []
        self.spawned: dict[str, FakeVehicle] = {}
        self.vehicles = FakeVehiclesApi(self)
        self.control = FakeControlApi(self)
        self.time = 0.0

    def _move(self, st: dict[str, Any], dt: float, now: float) -> None:
        script = st["script"]
        if script is not None:
            tau = now + dt - st["script_t0"]
            if tau <= script[0]["t"]:
                a = script[0]
                st["pos"] = (a["x"], a["y"], a["z"])
                return
            for a, b in zip(script, script[1:]):
                if a["t"] <= tau <= b["t"]:
                    span = b["t"] - a["t"]
                    f = 0.0 if span <= 0.0 else (tau - a["t"]) / span
                    st["pos"] = tuple(a[k] + (b[k] - a[k]) * f for k in ("x", "y", "z"))
                    return
            b = script[-1]
            st["pos"] = (b["x"], b["y"], b["z"])
            return
        line = st["line"]
        if line is None:
            if st["stopped"]:
                return
            x, y, z = st["pos"]
            st["pos"] = (x + st["speed"] * dt * math.cos(st["yaw"]), y + st["speed"] * dt * math.sin(st["yaw"]), z)
            return
        left = dt
        while left > 1e-12 and st["seg"] < len(line) - 1:
            a, b = line[st["seg"]], line[st["seg"] + 1]
            length = math.dist(a["pos"], b["pos"])
            v = a["speed"]
            if length <= 1e-9:
                st["seg"] += 1
                continue
            seg_dur = length / v if v > 0.0 else math.inf
            remain = seg_dur - st["seg_t"]
            if left < remain:
                st["seg_t"] += left
                left = 0.0
            else:
                left -= remain if math.isfinite(remain) else left
                st["seg"] += 1
                st["seg_t"] = 0.0
                if not math.isfinite(remain):
                    break
        i = st["seg"]
        if i >= len(line) - 1:
            st["pos"] = line[-1]["pos"]
            return
        a, b = line[i], line[i + 1]
        length = math.dist(a["pos"], b["pos"])
        f = 0.0 if length == 0.0 or a["speed"] <= 0.0 else min(1.0, st["seg_t"] * a["speed"] / length)
        st["pos"] = tuple(a["pos"][k] + (b["pos"][k] - a["pos"][k]) * f for k in range(3))

    def position(self, vehicle: FakeVehicle | str) -> tuple[float, float, float]:
        vid = vehicle if isinstance(vehicle, str) else vehicle.vid
        return tuple(self.spawned[vid].state["pos"])  # type: ignore[return-value]
