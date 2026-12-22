"""Closed-loop RL Phase 3b: procedural targeted scenario generator & validator.

Seeded, deterministic generator for six targeted closed-loop scenario families
(cut_in, lead_hard_brake, lane_merge, sharp_curve, stalled_obstacle, occlusion_reveal) with a
hard run_up_s >= 15.0 pre-event run-up, scenario-fit durations, a runtime-probed
physical-feasibility validator, and a versioned, self-contained BeamNG scenario / collector
JSON spec with atomic save + round-trip load.

Pure stdlib + numpy, torch-free, 0 VRAM. Opt-in / default OFF
(ProceduralScenarioConfig.enabled = False); importing this module has no side effects and
never touches the global random / numpy.random state.

Conventions follow the recorder (python/collect/clip_mode.py): map west_coast_usa, ego model
sbr (bbox width 2.00 m), lane width 4.0 m (recorded state.jsonl road.lane_width_m), default
speed clamp 8-17 m/s.

Road frame: s_m = arc length along the road centre from the ego spawn, d_m = lateral offset
(left positive). Lane k has centre d = k * lane_width_m. Positions are vehicle centres.
Nothing here drives a live BeamNG; actor maneuvers are exported as parameters plus kinematic
reference waypoints (same status as GVDP-30 scenario_gen, which is not on main).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 1
GENERATOR_NAME = "gvd.rl.procedural_scenarios"

SCENARIO_TYPES: tuple[str, ...] = (
    "cut_in",
    "lead_hard_brake",
    "lane_merge",
    "sharp_curve",
    "stalled_obstacle",
    "occlusion_reveal",
)
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")

EVENT_TAGS: dict[str, str] = {
    "cut_in": "cut_in",
    "lead_hard_brake": "lead_hard_brake",
    "lane_merge": "merge",
    "sharp_curve": "sharp_curve",
    "stalled_obstacle": "stalled_obstacle",
    "occlusion_reveal": "occlusion_reveal",
}
SPAWN_KIND: dict[str, str] = {
    "cut_in": "highway",
    "lead_hard_brake": "highway",
    "lane_merge": "ramp",
    "sharp_curve": "city",
    "stalled_obstacle": "highway",
    "occlusion_reveal": "city",
}

DEFAULT_ENABLED = False
MIN_RUN_UP_S = 15.0
DEFAULT_MAP = "west_coast_usa"
EGO_MODEL = "sbr"
LANE_WIDTH_M = 4.0
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 2.0

MIN_SPEED_MPS = 3.0
MAX_SPEED_MPS = 33.0
MAX_A_LAT_MPS2 = 6.5
MAX_DECEL_MPS2 = 8.0
MAX_SOLVABLE_DECEL_MPS2 = 6.0
MIN_INITIAL_GAP_M = 5.0
MIN_LATERAL_CLEARANCE_M = 0.5
STANDSTILL_GAP_M = 2.0
REACTION_TIME_S = 0.7
MIN_TTC_S = 1.5
MAX_TTC_S = 8.0
CURVE_STRAIGHT_AFTER_M = 30.0
ROAD_MARGIN_M = 50.0
WAYPOINT_DT_S = 0.5
GRID = 6
_EPS = 1e-6
_INF = math.inf
_TRAJ_TOL = 2e-3
_METRIC_TOL = 2e-3
MAX_WAYPOINTS = 2000
_NO_CONFLICT_TTC_S = 999.0

# Peak |d^2/du^2| of the quintic smoothstep 10u^3 - 15u^4 + 6u^5 is 10/sqrt(3).
QUINTIC_PEAK_ACCEL = 10.0 / math.sqrt(3.0)

TTC_WINDOWS: dict[str, tuple[float, float]] = {
    "easy": (5.0, 6.5),
    "medium": (3.6, 4.8),
    "hard": (2.4, 3.3),
}
SPEED_RANGES: dict[str, tuple[float, float]] = {
    "cut_in": (12.0, 20.0),
    "lead_hard_brake": (12.0, 20.0),
    "lane_merge": (12.0, 20.0),
    "sharp_curve": (8.0, 16.0),
    "stalled_obstacle": (10.0, 18.0),
    "occlusion_reveal": (8.0, 14.0),
}


@dataclass(frozen=True)
class Timing:
    run_up_s: float
    event_trigger_s: float
    event_duration_s: float
    recovery_s: float
    total_duration_s: float


@dataclass(frozen=True)
class Ego:
    model: str
    lane: int
    speed_mps: float
    length_m: float
    width_m: float
    spawn: dict[str, Any]
    maneuver: dict[str, Any]
    waypoints: list[dict[str, float]]


@dataclass(frozen=True)
class Actor:
    id: str
    role: str
    lane: int
    speed_mps: float
    length_m: float
    width_m: float
    spawn: dict[str, Any]
    trigger_time_s: float
    trigger_gap_m: float | None
    maneuver: dict[str, Any]
    waypoints: list[dict[str, float]]


@dataclass(frozen=True)
class Road:
    lanes: int
    lane_width_m: float
    segment_length_m: float
    curve_radius_m: float | None
    curve_direction: str | None
    curve_angle_deg: float | None
    curve_start_s_m: float | None
    merge_taper_length_m: float | None
    merge_side: str | None


@dataclass(frozen=True)
class Collector:
    capture: dict[str, bool]
    min_context_s: float
    target_duration_s: float
    expected_event_tag: str
    spawn_kind: str
    ego_model: str


@dataclass(frozen=True)
class ScenarioSpec:
    schema_version: int
    generator: str
    scenario_id: str
    scenario_type: str
    seed: int
    difficulty: str
    map_name: str
    timing: Timing
    ego: Ego
    actors: list[Actor]
    road: Road
    collector: Collector
    feasibility_metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    ok: bool
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "violations": list(self.violations), "metrics": dict(self.metrics)}


@dataclass(frozen=True)
class ProceduralScenarioConfig:
    """Opt-in switch for callers; default OFF."""

    enabled: bool = DEFAULT_ENABLED
    count_per_type: int = 1
    difficulty: str | None = None


def _r(x: float) -> float:
    return float(round(float(x), GRID)) + 0.0


def _is_num(x: Any) -> bool:
    t = type(x)
    return (t is float or t is int or isinstance(x, (int, float, np.integer, np.floating))) and t is not bool


def _finite(x: Any) -> bool:
    return _is_num(x) and math.isfinite(float(x))


_NONFINITE_FAST = (int, str, bool, type(None))


def _nonfinite_paths(obj: Any, path: str = "") -> list[str]:
    """Paths of NaN/Inf floats anywhere in a JSON-like structure (ints/strings cannot be non-finite)."""
    t = type(obj)
    if t in _NONFINITE_FAST:
        return []
    out: list[str] = []
    if t is dict:
        for k, v in obj.items():
            tv = type(v)
            if tv is float:
                if v != v or v == _INF or v == -_INF:
                    out.append(f"{path}.{k}" if path else str(k))
            elif tv not in _NONFINITE_FAST:
                out.extend(_nonfinite_paths(v, f"{path}.{k}" if path else str(k)))
    elif t is list:
        for i, v in enumerate(obj):
            tv = type(v)
            if tv is float:
                if v != v or v == _INF or v == -_INF:
                    out.append(f"{path}[{i}]")
            elif tv not in _NONFINITE_FAST:
                out.extend(_nonfinite_paths(v, f"{path}[{i}]"))
    elif isinstance(obj, (dict, list, tuple)):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in items:
            sub = f"{path}.{k}" if isinstance(obj, dict) and path else (str(k) if isinstance(obj, dict) else f"{path}[{k}]")
            out.extend(_nonfinite_paths(v, sub))
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            out.append(path or "<root>")
    return out


def _quintic(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _lane_center(lane: int, lane_width: float) -> float:
    return float(lane) * lane_width


def _check_run_up(run_up_s: Any) -> float:
    if not _finite(run_up_s) or float(run_up_s) < MIN_RUN_UP_S:
        raise ValueError(f"run_up_s must be finite and >= {MIN_RUN_UP_S} s, got {run_up_s!r}")
    return float(run_up_s)


def _rng(scenario_type: str, seed: int) -> np.random.Generator:
    """Isolated generator keyed by (family, seed); never touches global RNG state."""
    words = [int(seed) & 0xFFFFFFFFFFFFFFFF, SCENARIO_TYPES.index(scenario_type) + 1]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def _lon_motion(t: float, v0: float, t_brake: float | None, decel: float | None) -> tuple[float, float]:
    """Distance travelled and speed at time t: cruise v0, then brake at decel from t_brake to stop."""
    if t_brake is None or decel is None or decel <= 0.0 or t <= t_brake:
        return v0 * t, v0
    tb = t - t_brake
    t_stop = v0 / decel
    if tb >= t_stop:
        return v0 * t_brake + v0 * v0 / (2.0 * decel), 0.0
    return v0 * t_brake + v0 * tb - 0.5 * decel * tb * tb, v0 - decel * tb


def _actor_state(actor: Mapping[str, Any], t: float) -> tuple[float, float, float]:
    """(s, d, speed) of an actor at time t, from its spawn + maneuver profile."""
    m = actor["maneuver"]
    kind = m["kind"]
    sp = actor["spawn"]
    s0, d0 = float(sp["s_m"]), float(sp["d_m"])
    v = float(actor["speed_mps"])
    trig = float(actor["trigger_time_s"])
    if kind == "lane_change":
        T = float(m["lateral_duration_s"])
        d = d0 + (float(m["target_d_m"]) - d0) * _quintic((t - trig) / T)
        return s0 + v * t, d, v
    if kind == "hard_brake":
        s, spd = _lon_motion(t, v, trig, float(m["decel_mps2"]))
        return s0 + s, d0, spd
    if kind == "emerge":
        t_em = float(m["emerge_start_s"])
        T = float(m["lateral_duration_s"])
        d = d0 + (float(m["target_d_m"]) - d0) * _quintic((t - t_em) / T)
        return s0, d, 0.0
    return s0 + v * t, d0, v


def _ego_state(ego: Mapping[str, Any], t: float) -> tuple[float, float, float]:
    m = ego["maneuver"]
    sp = ego["spawn"]
    s0, d0 = float(sp["s_m"]), float(sp["d_m"])
    v = float(ego["speed_mps"])
    d = d0
    if m["kind"] == "merge":
        T = float(m["lateral_duration_s"])
        d = d0 + (float(m["target_d_m"]) - d0) * _quintic((t - float(m["start_s"])) / T)
    return s0 + v * t, d, v


def _times(total: float) -> list[float]:
    n = int(math.floor(total / WAYPOINT_DT_S + 1e-9))
    ts = [_r(i * WAYPOINT_DT_S) for i in range(n + 1)]
    if total - ts[-1] > 1e-9:
        ts.append(_r(total))
    return ts


def _waypoints(fn, times: Sequence[float]) -> list[dict[str, float]]:
    out = []
    for t in times:
        s, d, v = fn(t)
        out.append({"t_s": _r(t), "s_m": _r(s), "d_m": _r(d), "speed_mps": _r(v)})
    return out


def _boxes_clearance(ds: float, dd: float, length: float, width: float) -> tuple[bool, float, float, float]:
    """(overlap, separation, longitudinal bumper gap, lateral side gap) of axis-aligned boxes."""
    lon_gap = abs(ds) - length
    lat_gap = abs(dd) - width
    overlap = lon_gap < 0.0 and lat_gap < 0.0
    return overlap, max(lon_gap, lat_gap), lon_gap, lat_gap


def _fail(violations: list[str], metrics: dict[str, float] | None = None) -> ValidationResult:
    return ValidationResult(ok=False, violations=violations, metrics=metrics or {})


def _to_dict(spec: Any) -> dict[str, Any] | None:
    if isinstance(spec, ScenarioSpec):
        return spec.to_dict()
    if isinstance(spec, dict):
        return dict(spec)
    return None


def _need(d: Any, keys: Iterable[str], where: str, violations: list[str]) -> bool:
    if not isinstance(d, Mapping):
        violations.append(f"missing_field: {where} is not an object")
        return False
    ok = True
    for k in keys:
        if k not in d:
            violations.append(f"missing_field: {where}.{k}")
            ok = False
    return ok


REQUIRED_ROLES: dict[str, tuple[str, ...]] = {
    "cut_in": ("cut_in_vehicle",),
    "lead_hard_brake": ("lead_vehicle",),
    "lane_merge": ("target_lane_vehicle",),
    "sharp_curve": ("curve_marker",),
    "stalled_obstacle": ("stalled_vehicle",),
    "occlusion_reveal": ("occluder", "emerging_hazard"),
}
HAZARD_ROLES = ("cut_in_vehicle", "lead_vehicle", "stalled_vehicle", "emerging_hazard")


def validate_scenario(spec: Any, *, check_stored: bool = True) -> ValidationResult:
    """Pure, deterministic physical-feasibility check of a scenario spec (dict or ScenarioSpec)."""
    d = _to_dict(spec)
    if d is None:
        return _fail(["malformed_spec: spec is not an object"])
    violations: list[str] = []
    metrics: dict[str, float] = {}

    bad = _nonfinite_paths(d)
    if bad:
        violations.append("non_finite: " + ", ".join(bad[:8]))

    stype = d.get("scenario_type")
    if stype not in SCENARIO_TYPES:
        return _fail(violations + [f"unknown_scenario_type: {stype!r}"])
    if d.get("schema_version") != SCHEMA_VERSION:
        violations.append(f"schema_version: expected {SCHEMA_VERSION}, got {d.get('schema_version')!r}")
    if d.get("difficulty") not in DIFFICULTIES:
        violations.append(f"unknown_difficulty: {d.get('difficulty')!r}")

    if not (
        _need(d.get("timing"), ("run_up_s", "event_trigger_s", "event_duration_s", "recovery_s", "total_duration_s"), "timing", violations)
        and _need(d.get("ego"), ("lane", "speed_mps", "length_m", "width_m", "spawn", "maneuver", "waypoints"), "ego", violations)
        and _need(d.get("road"), ("lanes", "lane_width_m", "segment_length_m"), "road", violations)
        and _need(d.get("collector"), ("min_context_s", "target_duration_s", "expected_event_tag"), "collector", violations)
    ):
        return _fail(violations)
    actors = d.get("actors")
    if not isinstance(actors, list) or not actors:
        return _fail(violations + ["missing_field: actors (non-empty list)"])
    for i, a in enumerate(actors):
        if not _need(a, ("role", "speed_mps", "length_m", "width_m", "spawn", "trigger_time_s", "maneuver", "waypoints"), f"actors[{i}]", violations):
            return _fail(violations)
        if not _need(a["spawn"], ("s_m", "d_m", "lane"), f"actors[{i}].spawn", violations):
            return _fail(violations)
        if not isinstance(a["maneuver"], Mapping) or "kind" not in a["maneuver"]:
            return _fail(violations + [f"missing_field: actors[{i}].maneuver.kind"])
    ego = d["ego"]
    if not _need(ego["spawn"], ("s_m", "d_m"), "ego.spawn", violations):
        return _fail(violations)
    if not isinstance(ego["maneuver"], Mapping) or "kind" not in ego["maneuver"]:
        return _fail(violations + ["missing_field: ego.maneuver.kind"])
    if bad:
        return _fail(violations)

    timing, road, coll = d["timing"], d["road"], d["collector"]
    nums: dict[str, Any] = {
        "run_up": timing["run_up_s"], "trigger": timing["event_trigger_s"], "event": timing["event_duration_s"],
        "recovery": timing["recovery_s"], "total": timing["total_duration_s"], "v": ego["speed_mps"],
        "lw": road["lane_width_m"], "seg": road["segment_length_m"], "ego_len": ego["length_m"],
        "ego_wid": ego["width_m"], "ego_s0": ego["spawn"]["s_m"], "ego_d0": ego["spawn"]["d_m"],
        "ctx": coll["min_context_s"],
    }
    for i, a in enumerate(actors):
        nums[f"actor{i}.speed"] = a["speed_mps"]
        nums[f"actor{i}.trigger"] = a["trigger_time_s"]
        nums[f"actor{i}.len"] = a["length_m"]
        nums[f"actor{i}.wid"] = a["width_m"]
    nonnum = [k for k, val in nums.items() if not _finite(val)]
    if nonnum:
        return _fail(violations + [f"non_numeric: {', '.join(nonnum)}"])
    run_up = float(timing["run_up_s"])
    trig_t = float(timing["event_trigger_s"])
    ev_dur = float(timing["event_duration_s"])
    rec = float(timing["recovery_s"])
    total = float(timing["total_duration_s"])
    v = float(ego["speed_mps"])
    lw = float(road["lane_width_m"])
    ego_len, ego_wid = float(ego["length_m"]), float(ego["width_m"])
    ego_d0 = float(ego["spawn"]["d_m"])

    if run_up < MIN_RUN_UP_S:
        violations.append(f"run_up_too_short: run_up_s={run_up} < {MIN_RUN_UP_S}")
    if abs(trig_t - run_up) > 1e-6:
        violations.append(f"trigger_time_mismatch: event_trigger_s={trig_t} != run_up_s={run_up}")
    metrics["run_up_s"] = run_up

    if ev_dur <= 0.0:
        violations.append(f"event_duration_nonpositive: {ev_dur}")
    if rec <= 0.0:
        violations.append(f"recovery_nonpositive: {rec}")
    if total + 1e-9 < run_up + ev_dur + rec:
        violations.append(f"duration_fit: total_duration_s={total} < run_up+event+recovery={run_up + ev_dur + rec}")
    metrics["total_duration_s"] = total
    if not _finite(coll["target_duration_s"]) or abs(float(coll["target_duration_s"]) - total) > 1e-6:
        violations.append("collector_duration_mismatch: collector.target_duration_s != timing.total_duration_s")
    if float(coll["min_context_s"]) < MIN_RUN_UP_S or float(coll["min_context_s"]) > run_up + 1e-9:
        violations.append(f"collector_context_short: min_context_s={coll['min_context_s']} (need {MIN_RUN_UP_S} <= x <= run_up_s)")
    if coll["expected_event_tag"] != EVENT_TAGS[stype]:
        violations.append(f"event_tag_mismatch: {coll['expected_event_tag']!r} != {EVENT_TAGS[stype]!r}")

    metrics["ego_speed_mps"] = v
    if not (MIN_SPEED_MPS <= v <= MAX_SPEED_MPS):
        violations.append(f"ego_speed_out_of_bounds: ego_speed_mps={v} (need {MIN_SPEED_MPS} <= v <= {MAX_SPEED_MPS})")
    if lw <= 0.0 or ego_len <= 0.0 or ego_wid <= 0.0:
        return _fail(violations + ["non_positive_geometry: lane width / vehicle size"], metrics)
    for i, a in enumerate(actors):
        if float(a["length_m"]) <= 0.0 or float(a["width_m"]) <= 0.0:
            violations.append(
                f"non_positive_geometry: actors[{i}] length_m={a['length_m']} width_m={a['width_m']} (need both > 0)"
            )
    if not (total > 0.0) or total / WAYPOINT_DT_S > MAX_WAYPOINTS:
        return _fail(violations + [f"duration_out_of_range: total_duration_s={total}"], metrics)

    roles = {a["role"]: a for a in actors}
    missing_roles = [r for r in REQUIRED_ROLES[stype] if r not in roles]
    if missing_roles:
        return _fail(violations + [f"missing_actor_role: {r}" for r in missing_roles], metrics)

    def mnum(m: Mapping[str, Any], key: str, where: str) -> float | None:
        if key not in m or not _finite(m[key]):
            violations.append(f"missing_field: {where}.{key} (finite number)")
            return None
        return float(m[key])

    a_lat = 0.0
    completion = 0.0
    em = ego["maneuver"]
    try:
        if stype == "lane_merge":
            if em["kind"] != "merge":
                violations.append(f"maneuver_kind: ego.maneuver.kind={em['kind']!r}, expected 'merge'")
            T = mnum(em, "lateral_duration_s", "ego.maneuver")
            tgt = mnum(em, "target_d_m", "ego.maneuver")
            st = mnum(em, "start_s", "ego.maneuver")
            if T is None or tgt is None or st is None:
                return _fail(violations, metrics)
            if T <= 0.0:
                return _fail(violations + [f"lateral_duration_nonpositive: {T}"], metrics)
            a_lat = QUINTIC_PEAK_ACCEL * abs(tgt - ego_d0) / (T * T)
            completion = max(0.0, st - trig_t) + T
            if abs(st - trig_t) > 1e-6:
                violations.append(f"trigger_time_mismatch: ego merge start {st} != run_up {trig_t}")
            taper = road.get("merge_taper_length_m")
            if not _finite(taper) or float(taper) + 1e-6 < v * T:
                violations.append(f"merge_taper_short: merge_taper_length_m={taper} < v*T={v * T:.3f}")
            if abs(abs(tgt - ego_d0) - lw) > 1e-6:
                violations.append("merge_lateral_shift: ego merge must shift exactly one lane")
            tv = roles["target_lane_vehicle"]
            if abs(float(tv["spawn"]["d_m"]) - tgt) > 1e-6:
                violations.append(
                    f"target_lane_mismatch: target_lane_vehicle d_m={tv['spawn']['d_m']} != ego merge target_d_m={tgt}"
                )
        elif em["kind"] != "lane_keep":
            violations.append(f"maneuver_kind: ego.maneuver.kind={em['kind']!r}, expected 'lane_keep'")

        if stype == "sharp_curve":
            R = road.get("curve_radius_m")
            if not _finite(R) or float(R) <= 0.0:
                violations.append(f"curve_radius_nonpositive: curve_radius_m={R!r}")
            else:
                a_lat = v * v / float(R)
                ang = road.get("curve_angle_deg")
                if not _finite(ang) or not (0.0 < float(ang) <= 180.0):
                    violations.append(f"curve_angle_invalid: {ang!r}")
                else:
                    completion = float(R) * math.radians(float(ang)) / max(v, _EPS)
                cs = road.get("curve_start_s_m")
                ego_at_trig = float(ego["spawn"]["s_m"]) + v * trig_t
                if not _finite(cs) or abs(float(cs) - ego_at_trig) > 1e-3:
                    violations.append(f"curve_start_mismatch: curve_start_s_m={cs!r}, ego at trigger s={ego_at_trig:.3f}")
        if stype == "cut_in":
            a = roles["cut_in_vehicle"]
            T = mnum(a["maneuver"], "lateral_duration_s", "cut_in.maneuver")
            tgt = mnum(a["maneuver"], "target_d_m", "cut_in.maneuver")
            if T is None or tgt is None:
                return _fail(violations, metrics)
            if T <= 0.0:
                return _fail(violations + [f"lateral_duration_nonpositive: {T}"], metrics)
            a_lat = QUINTIC_PEAK_ACCEL * abs(tgt - float(a["spawn"]["d_m"])) / (T * T)
            completion = T  # the lane change itself must finish inside the event window
            if a["maneuver"]["kind"] != "lane_change":
                violations.append(f"maneuver_kind: cut_in_vehicle kind={a['maneuver']['kind']!r}, expected 'lane_change'")
            if abs(float(a["trigger_time_s"]) - trig_t) > 1e-6:
                violations.append("trigger_time_mismatch: cut-in trigger != run_up")
            if abs(tgt - ego_d0) > 1e-6:
                violations.append("cut_in_target_lane: cut-in vehicle must finish in the ego lane")
            if abs(float(a["spawn"]["d_m"]) - ego_d0) < lw - 1e-6:
                violations.append("cut_in_start_lane: cut-in vehicle must start in an adjacent lane")
        if stype == "lead_hard_brake":
            a = roles["lead_vehicle"]
            dec = mnum(a["maneuver"], "decel_mps2", "lead.maneuver")
            if dec is None:
                return _fail(violations, metrics)
            metrics["lead_decel_mps2"] = dec
            if a["maneuver"]["kind"] != "hard_brake":
                violations.append(f"maneuver_kind: lead_vehicle kind={a['maneuver']['kind']!r}, expected 'hard_brake'")
            if abs(float(a["spawn"]["d_m"]) - ego_d0) > 1e-6:
                violations.append(f"lead_lane_mismatch: lead_vehicle d_m={a['spawn']['d_m']} != ego lane d_m={ego_d0}")
            if dec <= 0.0 or dec > MAX_DECEL_MPS2:
                violations.append(f"lead_decel_exceeded: lead decel {dec} (need 0 < a <= {MAX_DECEL_MPS2})")
            if abs(float(a["trigger_time_s"]) - trig_t) > 1e-6:
                violations.append("trigger_time_mismatch: lead brake trigger != run_up")
        if stype == "occlusion_reveal":
            hz0 = roles["emerging_hazard"]
            T = mnum(hz0["maneuver"], "lateral_duration_s", "hazard.maneuver")
            t_em = mnum(hz0["maneuver"], "emerge_start_s", "hazard.maneuver")
            if T is None or t_em is None:
                return _fail(violations, metrics)
            if T <= 0.0:
                return _fail(violations + [f"lateral_duration_nonpositive: {T}"], metrics)
            if hz0["maneuver"]["kind"] != "emerge":
                violations.append(
                    f"maneuver_kind: emerging_hazard kind={hz0['maneuver']['kind']!r}, expected 'emerge'"
                )
            if abs(t_em + T - trig_t) > 1e-6:
                violations.append(f"reveal_time_mismatch: hazard emerge ends at {t_em + T}, reveal/trigger at {trig_t}")
            tgt = hz0["maneuver"].get("target_d_m")
            if not _finite(tgt) or abs(float(tgt) - ego_d0) > 1e-6:
                violations.append("reveal_target_lane: emerging hazard must end in the ego lane")
        if stype == "stalled_obstacle":
            a = roles["stalled_vehicle"]
            if abs(float(a["speed_mps"])) > 1e-9:
                violations.append(f"stalled_not_stationary: stalled_vehicle speed_mps={a['speed_mps']} != 0")
            if abs(float(a["spawn"]["d_m"]) - ego_d0) > 1e-6:
                violations.append(
                    f"stalled_lane_mismatch: stalled_vehicle d_m={a['spawn']['d_m']} != ego lane d_m={ego_d0}"
                )
    except (TypeError, ValueError) as exc:
        return _fail(violations + [f"malformed_spec: {exc}"], metrics)

    metrics["a_lat_mps2"] = a_lat
    if a_lat > MAX_A_LAT_MPS2 + 1e-9:
        violations.append(f"lateral_accel_exceeded: a_lat={a_lat:.3f} > {MAX_A_LAT_MPS2}")

    try:
        checks = [("ego", ego, lambda t: _ego_state(ego, t))]
        for i, a in enumerate(actors):
            checks.append((f"actors[{i}]", a, (lambda a: lambda t: _actor_state(a, t))(a)))
        for who, obj, fn in checks:
            wps = obj["waypoints"]
            if not isinstance(wps, list) or len(wps) < 2:
                violations.append(f"trajectory_mismatch: {who} has no waypoints")
                continue
            worst = 0.0
            for w in wps:
                if not isinstance(w, Mapping) or not all(_finite(w.get(k)) for k in ("t_s", "s_m", "d_m", "speed_mps")):
                    worst = math.inf
                    break
                s, dd, spd = fn(float(w["t_s"]))
                worst = max(worst, abs(s - float(w["s_m"])), abs(dd - float(w["d_m"])), abs(spd - float(w["speed_mps"])))
            if worst != math.inf and (abs(float(wps[0]["t_s"])) > 1e-9 or float(wps[-1]["t_s"]) + 1e-6 < total):
                worst = math.inf
            if worst > _TRAJ_TOL:
                violations.append(f"trajectory_mismatch: {who} waypoints differ from maneuver profile (max {worst:.4g})")
    except (TypeError, ValueError, KeyError) as exc:
        violations.append(f"malformed_spec: waypoints: {exc}")

    dt = 0.1
    n = int(math.floor(trig_t / dt)) if trig_t > 0 else 0
    ts = [i * dt for i in range(n + 1)] + [max(trig_t, 0.0)]
    min_clear = math.inf
    overlap_hit = gap_hit = lat_hit = False
    try:
        for a in actors:
            length = 0.5 * (ego_len + float(a["length_m"]))
            width = 0.5 * (ego_wid + float(a["width_m"]))
            for t in ts:
                es, ed, _ = _ego_state(ego, t)
                s, dd, _ = _actor_state(a, t)
                overlap, sep, lon_gap, lat_gap = _boxes_clearance(s - es, dd - ed, length, width)
                min_clear = min(min_clear, sep)
                if overlap:
                    overlap_hit = True
                if lat_gap < -1e-9:  # same path laterally
                    if lon_gap + 1e-9 < MIN_INITIAL_GAP_M and (t < trig_t - 1e-9 or lon_gap < 0.0):
                        gap_hit = True
                elif lon_gap < 0.0:  # alongside in another lane
                    if lat_gap + 1e-9 < MIN_LATERAL_CLEARANCE_M:
                        lat_hit = True
    except (TypeError, ValueError, KeyError) as exc:
        return _fail(violations + [f"malformed_spec: clearance: {exc}"], metrics)
    if lw - ego_wid + 1e-9 < MIN_LATERAL_CLEARANCE_M:
        lat_hit = True
    if overlap_hit or gap_hit:
        violations.append(
            f"spawn_clearance: boxes overlap or same-lane bumper gap < {MIN_INITIAL_GAP_M} m at spawn / during run-up"
        )
    if lat_hit:
        violations.append(f"lateral_clearance: side clearance < {MIN_LATERAL_CLEARANCE_M} m")
    metrics["min_clearance_m"] = float(min_clear) if math.isfinite(min_clear) else 0.0

    ttc = _NO_CONFLICT_TTC_S
    req = 0.0
    stop_dist = v * v / (2.0 * MAX_SOLVABLE_DECEL_MPS2)

    def gap_to(a: Mapping[str, Any], t: float) -> float:
        es, _, _ = _ego_state(ego, t)
        s, _, _ = _actor_state(a, t)
        return s - es - 0.5 * (ego_len + float(a["length_m"]))

    hz: Mapping[str, Any] | None = None
    hazard_gap: float | None = None
    try:
        if stype == "cut_in":
            hz = roles["cut_in_vehicle"]
            g = gap_to(hz, trig_t)
            hazard_gap = g
            closing = v - float(hz["speed_mps"])
            if closing > _EPS:
                ttc = g / closing
                avail = g - STANDSTILL_GAP_M
                req = closing * closing / (2.0 * avail) if avail > 0 else math.inf
            if g < MIN_INITIAL_GAP_M:
                violations.append(f"trigger_gap_short: cut-in gap at trigger {g:.3f} < {MIN_INITIAL_GAP_M}")
        elif stype == "lane_merge":
            hz = roles["target_lane_vehicle"]
            T = float(em["lateral_duration_s"])
            t_end = trig_t + T
            g = gap_to(hz, t_end)
            closing = v - float(hz["speed_mps"])
            hazard_gap = gap_to(hz, trig_t)
            if g <= 0.0:
                violations.append("trigger_gap_short: target-lane vehicle is not ahead of ego when the merge ends")
            if closing > _EPS:
                ttc = g / closing  # TTC to the target-lane vehicle, measured when the merge ends
                avail = g - STANDSTILL_GAP_M
                req = closing * closing / (2.0 * avail) if avail > 0 else math.inf
        elif stype == "lead_hard_brake":
            hz = roles["lead_vehicle"]
            g = gap_to(hz, trig_t)
            hazard_gap = g
            vl = float(hz["speed_mps"])
            dec = float(hz["maneuver"]["decel_mps2"])
            ttc = _lead_brake_ttc(g, v, vl, dec)
            lead_travel = vl * vl / (2.0 * dec) if dec > 0 else math.inf
            avail = g + lead_travel - v * REACTION_TIME_S - STANDSTILL_GAP_M
            req = v * v / (2.0 * avail) if avail > 0 else math.inf
            stop_dist = v * REACTION_TIME_S + v * v / (2.0 * MAX_SOLVABLE_DECEL_MPS2)
            if g <= 0.0:
                violations.append("spawn_clearance: lead is not ahead of ego at the trigger")
        elif stype in ("stalled_obstacle", "occlusion_reveal"):
            hz = roles["stalled_vehicle"] if stype == "stalled_obstacle" else roles["emerging_hazard"]
            g = gap_to(hz, trig_t)
            hazard_gap = g
            ttc = g / v if v > 0 else math.inf
            avail = g - v * REACTION_TIME_S - STANDSTILL_GAP_M
            req = v * v / (2.0 * avail) if avail > 0 else math.inf
            stop_dist = v * REACTION_TIME_S + v * v / (2.0 * MAX_SOLVABLE_DECEL_MPS2)
            if g <= 0.0:
                violations.append("spawn_clearance: hazard is not ahead of ego at the trigger")
    except (TypeError, ValueError, KeyError) as exc:
        return _fail(violations + [f"malformed_spec: hazard kinematics: {exc}"], metrics)

    if hz is not None and hazard_gap is not None:
        metrics["trigger_gap_m"] = hazard_gap
        stored = hz.get("trigger_gap_m")
        if stype != "lane_merge" and stored is not None and (not _finite(stored) or abs(float(stored) - hazard_gap) > 1e-3):
            violations.append(f"trigger_gap_mismatch: stored {stored!r} != computed {hazard_gap:.3f}")
        if ttc < MIN_TTC_S:
            violations.append(f"ttc_too_low: ttc={ttc:.3f} < {MIN_TTC_S}")
        if ttc > MAX_TTC_S:
            violations.append(f"ttc_too_high: ttc={ttc:.3f} > {MAX_TTC_S}")
        if not (req <= MAX_SOLVABLE_DECEL_MPS2):
            violations.append(f"unsolvable_decel: req_decel={req:.3f} > {MAX_SOLVABLE_DECEL_MPS2}")
        if stype in ("stalled_obstacle", "occlusion_reveal", "cut_in"):
            completion = max(completion, ttc if math.isfinite(ttc) else 0.0)
        if stype == "lead_hard_brake":
            dec = float(hz["maneuver"]["decel_mps2"])
            vl = float(hz["speed_mps"])
            completion = max(ttc if math.isfinite(ttc) else 0.0, vl / dec if dec > 0 else math.inf)
    elif stype == "sharp_curve":
        ttc = completion
        R = road.get("curve_radius_m")
        v_safe = math.sqrt(MAX_A_LAT_MPS2 * float(R)) if _finite(R) and float(R) > 0 else 0.0
        req = 0.0 if v <= v_safe else (v * v - v_safe * v_safe) / (2.0 * max(v * run_up, _EPS))
        metrics["curve_safe_speed_mps"] = v_safe

    metrics["ttc_s"] = float(ttc)
    metrics["req_decel_mps2"] = float(req) if math.isfinite(req) else 1e9
    metrics["stopping_dist_m"] = float(stop_dist)
    metrics["event_completion_s"] = float(completion)
    if ev_dur > 0.0 and completion > ev_dur + 1e-6:
        violations.append(f"event_completion_exceeds_duration: completion {completion:.3f} > event_duration_s {ev_dur}")

    total_dist = v * total
    metrics["total_distance_m"] = total_dist
    seg = float(road["segment_length_m"])
    if seg + 1e-9 < total_dist:
        violations.append(f"road_too_short: segment_length_m={seg} < travel {total_dist:.3f}")
    if stype == "sharp_curve":
        end_needed = v * (trig_t + completion) + CURVE_STRAIGHT_AFTER_M
        if seg + 1e-9 < end_needed:
            violations.append(f"road_too_short: curve exit + straight needs {end_needed:.3f} m")

    metrics = {k: _r(val) for k, val in metrics.items()}
    if check_stored and isinstance(d.get("feasibility_metrics"), Mapping):
        for k, val in d["feasibility_metrics"].items():
            if k in metrics and (not _finite(val) or abs(float(val) - metrics[k]) > _METRIC_TOL):
                violations.append(f"metrics_mismatch: {k} stored {val!r} != computed {metrics[k]}")
    return ValidationResult(ok=not violations, violations=violations, metrics=metrics)


def _lead_brake_ttc(g: float, v: float, vl: float, dec: float) -> float:
    """Time until ego (constant v) reaches the lead's rear, lead braking at dec from vl."""
    if g <= 0.0:
        return 0.0
    if dec <= 0.0:
        closing = v - vl
        return g / closing if closing > _EPS else _NO_CONFLICT_TTC_S
    t_stop = vl / dec
    qa, qb, qc = 0.5 * dec, v - vl, -g
    disc = qb * qb - 4.0 * qa * qc
    if disc >= 0.0:
        root = (-qb + math.sqrt(disc)) / (2.0 * qa)
        if 0.0 <= root <= t_stop:
            return root
    gap_at_stop = g + (vl - v) * t_stop - 0.5 * dec * t_stop * t_stop
    if gap_at_stop <= 0.0:
        return t_stop
    if v <= _EPS:
        return _NO_CONFLICT_TTC_S
    return t_stop + gap_at_stop / v


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def generate_scenario(
    scenario_type: str,
    seed: int,
    *,
    difficulty: str | None = None,
    run_up_s: float | None = None,
    map_name: str = DEFAULT_MAP,
) -> ScenarioSpec:
    """Deterministically generate one validated scenario. Same inputs -> identical spec."""
    if scenario_type not in SCENARIO_TYPES:
        raise ValueError(f"unknown scenario_type {scenario_type!r}; choose from {SCENARIO_TYPES}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if difficulty is not None and difficulty not in DIFFICULTIES:
        raise ValueError(f"unknown difficulty {difficulty!r}; choose from {DIFFICULTIES}")
    if run_up_s is not None:
        _check_run_up(run_up_s)
    seed = int(seed)
    rng = _rng(scenario_type, seed)
    diff = difficulty if difficulty is not None else DIFFICULTIES[int(rng.integers(0, 3))]
    run_up = _r(float(run_up_s) if run_up_s is not None else MIN_RUN_UP_S + _u(rng, 0.0, 5.0))

    last: ValidationResult | None = None
    for _attempt in range(40):
        spec, res = _build(scenario_type, seed, diff, run_up, map_name, rng)
        if res.ok:
            return spec
        last = res
    raise RuntimeError(f"could not generate a feasible {scenario_type} scenario: {last.violations if last else '?'}")


def _build(stype: str, seed: int, diff: str, run_up: float, map_name: str, rng: np.random.Generator) -> tuple[ScenarioSpec, ValidationResult]:
    lw = LANE_WIDTH_M
    v = _r(_u(rng, *SPEED_RANGES[stype]))
    ttc_t = _r(_u(rng, *TTC_WINDOWS[diff]))
    recovery = _r(_u(rng, 4.0, 6.0))
    side = 1 if rng.random() < 0.5 else -1
    actors: list[dict[str, Any]] = []
    ego_m: dict[str, Any] = {"kind": "lane_keep"}
    road: dict[str, Any] = {
        "lanes": 3, "lane_width_m": lw, "segment_length_m": 0.0, "curve_radius_m": None, "curve_direction": None,
        "curve_angle_deg": None, "curve_start_s_m": None, "merge_taper_length_m": None, "merge_side": None,
    }
    half_len = VEHICLE_LENGTH_M
    completion = 0.0

    def actor(id_: str, role: str, lane: int, speed: float, s0: float, trig: float, gap: float | None, man: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": id_, "role": role, "lane": int(lane), "speed_mps": _r(speed), "length_m": VEHICLE_LENGTH_M,
            "width_m": VEHICLE_WIDTH_M, "spawn": {"s_m": _r(s0), "d_m": _r(_lane_center(lane, lw)), "lane": int(lane)},
            "trigger_time_s": _r(trig), "trigger_gap_m": None if gap is None else _r(gap), "maneuver": man, "waypoints": [],
        }

    if stype == "cut_in":
        closing = _r(_u(rng, 1.5, 3.5))
        vh = _r(v - closing)
        g = _r(ttc_t * closing)
        T = _r(_u(rng, 3.0, 4.5))
        s_trig = v * run_up + half_len + g
        actors.append(actor("a0", "cut_in_vehicle", side, vh, s_trig - vh * run_up, run_up, g, {
            "kind": "lane_change", "lateral_duration_s": T, "target_lane": 0, "target_d_m": 0.0,
            "lateral_speed_mps": _r(lw / T)}))
        completion = max(T, ttc_t)
    elif stype == "lead_hard_brake":
        dec = _r(_u(rng, 4.0, 6.5))
        g = _r(0.5 * dec * ttc_t * ttc_t)
        actors.append(actor("a0", "lead_vehicle", 0, v, half_len + g, run_up, g, {"kind": "hard_brake", "decel_mps2": dec}))
        completion = max(ttc_t, v / dec)
    elif stype == "lane_merge":
        T = _r(_u(rng, 4.0, 6.0))
        closing = _r(_u(rng, 1.5, 3.0))
        vh = _r(v - closing)
        g_end = _r(ttc_t * closing)
        t_end = run_up + T
        s_target_end = v * t_end + half_len + g_end
        actors.append(actor("a0", "target_lane_vehicle", side, vh, s_target_end - vh * t_end, run_up, None, {"kind": "constant"}))
        ego_m = {"kind": "merge", "start_s": run_up, "lateral_duration_s": T, "target_lane": side,
                 "target_d_m": _r(_lane_center(side, lw))}
        road["merge_taper_length_m"] = _r(v * T + _u(rng, 5.0, 20.0))
        road["merge_side"] = "left" if side > 0 else "right"
        road["lanes"] = 2
        completion = T
    elif stype == "sharp_curve":
        a_target = {"easy": (2.0, 3.0), "medium": (3.0, 4.0), "hard": (4.2, 5.2)}[diff]
        R = _r(v * v / _u(rng, *a_target))
        ang = _r(_u(rng, 60.0, 120.0))
        road.update({
            "lanes": 2, "curve_radius_m": R, "curve_direction": "left" if side > 0 else "right",
            "curve_angle_deg": ang, "curve_start_s_m": _r(v * run_up),
        })
        arc = R * math.radians(ang)
        mk = actor("a0", "curve_marker", -1, 0.0, v * run_up + arc + CURVE_STRAIGHT_AFTER_M * 0.5, run_up, None, {"kind": "static"})
        mk["spawn"]["d_m"] = _r(-(lw + VEHICLE_WIDTH_M))
        actors.append(mk)
        completion = arc / v
    elif stype == "stalled_obstacle":
        g = _r(ttc_t * v)
        actors.append(actor("a0", "stalled_vehicle", 0, 0.0, v * run_up + half_len + g, run_up, g, {"kind": "static"}))
        completion = ttc_t
    elif stype == "occlusion_reveal":
        g = _r(ttc_t * v)
        s_h = v * run_up + half_len + g
        T_em = _r(_u(rng, 1.0, 1.5))
        actors.append(actor("a0", "occluder", side, 0.0, s_h - _u(rng, 6.0, 10.0), run_up, None, {"kind": "static"}))
        hz = actor("a1", "emerging_hazard", 2 * side, 0.0, s_h, run_up, g, {
            "kind": "emerge", "emerge_start_s": _r(run_up - T_em), "lateral_duration_s": T_em,
            "target_lane": 0, "target_d_m": 0.0})
        hz["spawn"]["d_m"] = _r(side * (2.0 * lw))
        actors.append(hz)
        road["lanes"] = 2
        completion = ttc_t

    ev_dur = _r(completion + _u(rng, 0.5, 1.5))
    total = _r(run_up + ev_dur + recovery)
    seg = v * total + ROAD_MARGIN_M
    if stype == "sharp_curve":
        seg = max(seg, v * (run_up + completion) + CURVE_STRAIGHT_AFTER_M + ROAD_MARGIN_M)
    road["segment_length_m"] = _r(seg)

    times = _times(total)
    ego = {
        "model": EGO_MODEL, "lane": 0, "speed_mps": v, "length_m": VEHICLE_LENGTH_M, "width_m": VEHICLE_WIDTH_M,
        "spawn": {"s_m": 0.0, "d_m": 0.0, "lane": 0}, "maneuver": ego_m, "waypoints": [],
    }
    ego["waypoints"] = _waypoints(lambda t: _ego_state(ego, t), times)
    for a in actors:
        a["waypoints"] = _waypoints((lambda a: lambda t: _actor_state(a, t))(a), times)

    d = {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR_NAME,
        "scenario_id": f"{stype}_{diff}_seed{seed}",
        "scenario_type": stype,
        "seed": seed,
        "difficulty": diff,
        "map_name": map_name,
        "timing": {"run_up_s": run_up, "event_trigger_s": run_up, "event_duration_s": ev_dur, "recovery_s": recovery,
                   "total_duration_s": total},
        "ego": ego,
        "actors": actors,
        "road": road,
        "collector": {
            "capture": {"state": True, "gt": True, "cameras": True, "traffic_pose": True},
            "min_context_s": MIN_RUN_UP_S,
            "target_duration_s": total,
            "expected_event_tag": EVENT_TAGS[stype],
            "spawn_kind": SPAWN_KIND[stype],
            "ego_model": EGO_MODEL,
        },
        "feasibility_metrics": {},
    }
    for a in actors:
        if a["trigger_gap_m"] is not None and a["role"] in HAZARD_ROLES:
            es, _, _ = _ego_state(ego, run_up)
            hs, _, _ = _actor_state(a, run_up)
            a["trigger_gap_m"] = _r(hs - es - 0.5 * (float(ego["length_m"]) + float(a["length_m"])))
    res = validate_scenario(d, check_stored=False)
    d["feasibility_metrics"] = dict(res.metrics)
    return spec_from_dict(d), res


def generate_suite(
    seed: int,
    count_per_type: int = 1,
    types: Sequence[str] | None = None,
    *,
    difficulty: str | None = None,
    run_up_s: float | None = None,
) -> list[ScenarioSpec]:
    """Deterministic batch: count_per_type scenarios of each family, in family order."""
    fams = tuple(types) if types is not None else SCENARIO_TYPES
    for t in fams:
        if t not in SCENARIO_TYPES:
            raise ValueError(f"unknown scenario_type {t!r}")
    if isinstance(count_per_type, bool) or not isinstance(count_per_type, int) or count_per_type < 1:
        raise ValueError(f"count_per_type must be an int >= 1, got {count_per_type!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    out: list[ScenarioSpec] = []
    for t in fams:
        for i in range(count_per_type):
            sub = (int(seed) * 1_000_003 + SCENARIO_TYPES.index(t) * 10_007 + i) & 0xFFFFFFFF
            out.append(generate_scenario(t, sub, difficulty=difficulty, run_up_s=run_up_s))
    return out


def run_procedural_scenarios(
    config: ProceduralScenarioConfig | None,
    *,
    seed: int,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Opt-in runner helper: does nothing (returns []) unless config.enabled is True."""
    if config is None or not config.enabled:
        return []
    suite = generate_suite(seed, config.count_per_type, difficulty=config.difficulty)
    if out_dir is None:
        return []
    dst = Path(out_dir)
    return [save_beamng_spec(s, dst / f"{s.scenario_id}.json") for s in suite]


def _plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _plain(val) for k, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(val) for val in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def export_beamng_spec(spec: ScenarioSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Return the JSON-able dict for a scenario (plain Python types)."""
    d = spec.to_dict() if isinstance(spec, ScenarioSpec) else dict(spec)
    return _plain(d)


def spec_to_json(spec: ScenarioSpec | Mapping[str, Any]) -> str:
    return json.dumps(export_beamng_spec(spec), sort_keys=True, indent=2, allow_nan=False) + "\n"


def save_beamng_spec(spec: ScenarioSpec | Mapping[str, Any], path: Path | str) -> Path:
    """Atomically write the spec (temp file in the same dir + os.replace; temp cleaned on failure)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = spec_to_json(spec)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return dst


def _mk(cls, d: Mapping[str, Any]):
    names = {f.name for f in fields(cls)}
    missing = names - set(d)
    if missing:
        raise ValueError(f"{cls.__name__} missing fields: {sorted(missing)}")
    return cls(**{k: d[k] for k in names})


def spec_from_dict(d: Mapping[str, Any]) -> ScenarioSpec:
    try:
        return ScenarioSpec(
            schema_version=d["schema_version"],
            generator=d["generator"],
            scenario_id=d["scenario_id"],
            scenario_type=d["scenario_type"],
            seed=d["seed"],
            difficulty=d["difficulty"],
            map_name=d["map_name"],
            timing=_mk(Timing, d["timing"]),
            ego=_mk(Ego, d["ego"]),
            actors=[_mk(Actor, a) for a in d["actors"]],
            road=_mk(Road, d["road"]),
            collector=_mk(Collector, d["collector"]),
            feasibility_metrics=dict(d["feasibility_metrics"]),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed scenario spec: {exc}") from exc


def load_beamng_spec(path: Path | str) -> ScenarioSpec:
    """Load a spec JSON. Raises ValueError on corrupt / non-object / malformed content."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read scenario spec {path}: {exc}") from exc
    if not isinstance(d, dict):
        raise ValueError(f"scenario spec {path} is not a JSON object")
    return spec_from_dict(d)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Closed-loop RL Phase 3b procedural scenario generator (opt-in, offline).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--count-per-type", type=int, default=1)
    p.add_argument("--types", nargs="*", default=None, choices=list(SCENARIO_TYPES))
    p.add_argument("--difficulty", default=None, choices=list(DIFFICULTIES))
    p.add_argument("--run-up-s", type=float, default=None)
    p.add_argument("--validate", type=Path, default=None, help="validate an existing spec JSON instead of generating")
    args = p.parse_args(argv)
    if args.validate is not None:
        try:
            spec = load_beamng_spec(args.validate)
        except ValueError as exc:
            print(f"[procedural_scenarios] ERROR {exc}", file=sys.stderr)
            return 2
        res = validate_scenario(spec)
        print(json.dumps(res.to_dict(), sort_keys=True))
        return 0 if res.ok else 1
    if args.out_dir is None:
        p.error("--out-dir is required when generating")
    try:
        suite = generate_suite(args.seed, args.count_per_type, args.types, difficulty=args.difficulty, run_up_s=args.run_up_s)
    except ValueError as exc:
        print(f"[procedural_scenarios] ERROR {exc}", file=sys.stderr)
        return 2
    for s in suite:
        path = save_beamng_spec(s, args.out_dir / f"{s.scenario_id}.json")
        m = s.feasibility_metrics
        print(f"[procedural_scenarios] {s.scenario_id} total={s.timing.total_duration_s:.2f}s ttc={m.get('ttc_s')} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
