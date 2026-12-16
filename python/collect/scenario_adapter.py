"""Scenario adapter (GVDP-30 round 3): a generated scenario -> spawn and AI calls, offline-testable.

Turns one scenario from ``scenario_gen`` into a pure, JSON-able plan (``scenario_plan``) and applies that plan
to a duck-typed client (``execute_plan``): ``spawn``, ``set_line``, ``queue_lua_command``, ``advance``.
``FakeBeamNG`` is the offline stand-in for beamngpy; nothing here imports beamngpy or touches game files.

Frames: the plan is built in the road frame of the ego start (s ahead, d right-positive, as ``actor_track``),
then mapped to world with the ego start pose ``(x, y, z, heading_rad)`` (heading = travel direction, 0 = +x,
counter-clockwise): forward = (cos h, sin h), right = (sin h, -cos h).

Not wired into the recorder or the collector. Live execution in BeamNG is UNPROVEN (IQU45 offline).
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping

from python.collect import scenario_gen as sg

PLAN_KIND = "gvd_scenario_plan"
PLAN_STEP_S = 0.5  # spacing of the set_line nodes along the actor track
EGO_NAME = "ego"
ACTOR_NAME = "scenario_actor_0"
_SET_SPEED_RE = re.compile(r"^ai\.setSpeed\(([-+0-9.eE]+)\)$")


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
    events.append({"t": 0.0, "vehicle": EGO_NAME, "op": "lua", "command": 'ai.setSpeedMode("limit")'})
    events.append({"t": 0.0, "vehicle": EGO_NAME, "op": "lua", "command": f"ai.setSpeed({_r(v0)})"})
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
            events.append({"t": _r(a), "vehicle": EGO_NAME, "op": "lua", "command": f"ai.setSpeed({_r(mean_v)})"})
        if tc + sg.EGO_RAMP_S < duration:
            events.append({"t": _r(tc + sg.EGO_RAMP_S), "vehicle": EGO_NAME, "op": "lua", "command": f"ai.setSpeed({_r(v1)})"})

    # actor
    if actor["maneuver"] == "hold":
        events.append({"t": 0.0, "vehicle": ACTOR_NAME, "op": "lua", "command": 'ai.setMode("stop")'})
    else:
        times = _actor_times(actor, duration, step)
        pts = [to_world(pose, *sg.actor_track(actor, t)[:2]) for t in times]
        line = []
        for k, t in enumerate(times):
            if k < len(times) - 1:
                dt = times[k + 1] - times[k]
                v = math.dist(pts[k], pts[k + 1]) / dt if dt > 0.0 else 0.0
            else:
                v = line[-1]["speed"] if line else 0.0
            line.append({"pos": tuple(_r(c) for c in pts[k]), "speed": _r(v), "t": _r(t)})
        events.append({"t": 0.0, "vehicle": ACTOR_NAME, "op": "set_line", "line": line, "cling": not cross})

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


def execute_plan(plan: Mapping[str, Any], client: Any, vehicles: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Apply ``plan`` to ``client`` in time order, advancing the client clock between event times.

    Returns the list of calls made (name, args). Unknown plan vehicle names raise KeyError before anything is sent.
    """
    if not isinstance(plan, Mapping) or plan.get("kind") != PLAN_KIND:
        raise PlanError("not a scenario plan")
    names = {s["vehicle"] for s in plan["spawns"]} | {e["vehicle"] for e in plan["events"]}
    vmap = dict(vehicles) if vehicles is not None else {n: n for n in names}
    missing = sorted(n for n in names if n not in vmap)
    if missing:
        raise KeyError(f"no client vehicle for {missing}")
    calls: list[dict[str, Any]] = []
    for s in plan["spawns"]:
        client.spawn(vmap[s["vehicle"]], tuple(s["pos"]), tuple(s["rot_quat"]))
        calls.append({"op": "spawn", "vehicle": s["vehicle"]})
    now = 0.0
    for e in plan["events"]:
        t = float(e["t"])
        if t > now:
            client.advance(t - now)
            calls.append({"op": "advance", "dt": t - now})
            now = t
        name = vmap[e["vehicle"]]
        if e["op"] == "lua":
            client.queue_lua_command(name, e["command"])
        elif e["op"] == "set_line":
            client.set_line(name, [dict(n) for n in e["line"]], bool(e["cling"]))
        else:
            raise PlanError(f"unknown plan op {e['op']!r}")
        calls.append({"op": e["op"], "vehicle": e["vehicle"], "t": t})
    end = float(plan["duration_s"])
    if end > now:
        client.advance(end - now)
        calls.append({"op": "advance", "dt": end - now})
    return calls


class FakeBeamNG:
    """Offline stand-in for a beamngpy client + vehicles. Records calls; moves vehicles kinematically.

    A vehicle on a ``set_line`` moves node to node: the time from node i to i+1 is the segment length divided by
    the speed stored on node i (speed 0: it waits there). Otherwise it drives straight along its
    heading at its last ``ai.setSpeed``; ``ai.setMode("stop")`` holds it.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.vehicles: dict[str, dict[str, Any]] = {}
        self.time = 0.0

    def spawn(self, name: str, pos: Iterable[float], rot_quat: Iterable[float]) -> None:
        pos, rot = tuple(float(c) for c in pos), tuple(float(c) for c in rot_quat)
        self.calls.append(("spawn", name, pos, rot))
        yaw = 2.0 * math.atan2(rot[2], rot[3])
        self.vehicles[name] = {"pos": pos, "yaw": yaw, "speed": 0.0, "line": None, "stopped": False, "seg": 0, "seg_t": 0.0}

    def queue_lua_command(self, name: str, chunk: str) -> None:
        self.calls.append(("lua", name, chunk))
        v = self.vehicles[name]
        m = _SET_SPEED_RE.match(chunk)
        if m:
            v["speed"] = float(m.group(1))
        elif chunk == 'ai.setMode("stop")':
            v["stopped"] = True
            v["speed"] = 0.0

    def set_line(self, name: str, line: list[Mapping[str, Any]], cling: bool = True) -> None:
        self.calls.append(("set_line", name, [dict(n) for n in line], bool(cling)))
        v = self.vehicles[name]
        v["line"] = [dict(n) for n in line]
        v["seg"], v["seg_t"] = 0, 0.0
        if line:
            v["pos"] = tuple(float(c) for c in line[0]["pos"])

    def advance(self, dt: float) -> None:
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"advance needs a finite dt >= 0, got {dt!r}")
        self.calls.append(("advance", dt))
        for v in self.vehicles.values():
            self._move(v, dt)
        self.time += dt

    @staticmethod
    def _move(v: dict[str, Any], dt: float) -> None:
        line = v["line"]
        if line is None:
            if v["stopped"]:
                return
            x, y, z = v["pos"]
            v["pos"] = (x + v["speed"] * dt * math.cos(v["yaw"]), y + v["speed"] * dt * math.sin(v["yaw"]), z)
            return
        left = dt
        while left > 1e-12 and v["seg"] < len(line) - 1:
            a, b = line[v["seg"]], line[v["seg"] + 1]
            pa, pb = [float(c) for c in a["pos"]], [float(c) for c in b["pos"]]
            length = math.dist(pa, pb)
            mean_v = float(a["speed"])  # the speed stored on a node governs the segment that leaves it
            if length <= 1e-9:
                # repeated point: the actor waits there (before its trigger / after its maneuver) until the next node's time
                seg_dur = float(b["t"]) - float(a["t"]) if "t" in a and "t" in b else 0.0
            else:
                seg_dur = length / mean_v if mean_v > 0.0 else math.inf
            remain = seg_dur - v["seg_t"]
            if left < remain:
                v["seg_t"] += left
                left = 0.0
            else:
                left -= remain if math.isfinite(remain) else left
                v["seg"] += 1
                v["seg_t"] = 0.0
                if not math.isfinite(remain):
                    break
        i = v["seg"]
        if i >= len(line) - 1:
            v["pos"] = tuple(float(c) for c in line[-1]["pos"])
            return
        a, b = line[i], line[i + 1]
        pa, pb = [float(c) for c in a["pos"]], [float(c) for c in b["pos"]]
        length = math.dist(pa, pb)
        mean_v = float(a["speed"])
        f = 0.0 if length == 0.0 or mean_v <= 0.0 else min(1.0, v["seg_t"] * mean_v / length)
        v["pos"] = tuple(pa[k] + (pb[k] - pa[k]) * f for k in range(3))

    def position(self, name: str) -> tuple[float, float, float]:
        return tuple(self.vehicles[name]["pos"])  # type: ignore[return-value]
