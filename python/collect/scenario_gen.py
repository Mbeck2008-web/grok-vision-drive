"""Scripted, randomized scenario generator (GVDP-30). Stdlib only, no BeamNG.

Scenarios as code. A seeded, pure generator draws bounded scenarios from four
families so long unattended recordings keep meeting new situations:

* ``cut_in``           a car in the next lane moves into the ego lane ahead,
* ``red_light_runner`` a car crosses the ego path at a junction against its signal,
* ``stalled_car``      a stationary car in or beside the ego lane,
* ``normal_traffic``   a plain lead car and ambient traffic, no hazard.

A scenario is a plain JSON-able dict: map, spawn (seed + kind), time of day,
weather, traffic count, clip length, the ego speed profile and route kind
(``ego``), and the instance motion (``actors``). ``ScenarioGenerator.draw(index,
attempt)`` is pure: the same (seed, index, attempt) gives the same dict on every
host (``random.Random(str)``, as ``clip_mode.clip_rng`` does). Every float is
rounded to a grid (``STEPS``) so the canonical JSON, and so ``scenario_hash``,
is stable. The hash covers every field of the scenario and nothing else
(provenance such as the session seed lives outside the dict).

``Registry`` is the dedupe memory and the coverage table: it holds every hash
ever accepted and counts scenarios per family and bucket
(``map|time-of-day|weather|traffic|ego speed``). ``Registry.save`` is atomic;
``Registry.load`` raises on a corrupt or foreign file instead of starting empty,
because an empty memory would silently allow repeats.

Geometry rulings (GVD, spec AC 8-10; every number is a named constant below so it is easy to change):

* cut-in: the car starts alongside or ahead of the ego and finishes its lane change ``CUT_IN_END_GAP_M`` (8-40 m)
  ahead of it; it is never behind during the lane change,
* lead car: the gap to the ego stays above ``LEAD_MIN_GAP_M`` for the whole clip,
* red-light runner: it reaches the conflict point within ``RUNNER_ARRIVAL_TOL_S`` (1.0 s) of the ego's planned arrival.

"The ego" for the cut-in and lead rules is the worst case: it holds any constant speed inside its clamp
``[min(speed0, speed1), max(speed0, speed1)]`` (what the collector's speed clamp allows). For the runner it is the ego
speed profile (``ego_position``: speed0 until ``speed_change_t_s``, a ``EGO_RAMP_S`` ramp, then speed1).
``validate(..., geometry=True)`` checks them; the generator only returns scenarios that pass.

What the live collector does with a scenario today is decided in
``clip_mode.scenario_clip_plan``: it can act on map, spawn seed and kind,
traffic count, weather, time of day, clip length, the ego speed clamp and the
cut-in ``--traffic-ahead-m``. The actor maneuvers and the ego route kind are
recorded as parameters only; no collector code executes them yet, and nothing
here has run against a live BeamNG (unproven). ``actor_track`` is the offline
kinematic reference for what those maneuvers mean.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = 1
FAMILIES: tuple[str, ...] = ("cut_in", "red_light_runner", "stalled_car", "normal_traffic")
WEATHERS: tuple[str, ...] = ("clear", "rain", "fog")
WEATHER_WEIGHTS: tuple[float, ...] = (0.6, 0.2, 0.2)
SPAWN_KINDS: tuple[str, ...] = ("city", "highway", "ramp")
DECK_MAP = "west_coast_usa"  # the map whose spawn deck has highway/ramp pools (== clip_mode.DECK_MAP)
TRAFFIC_MAX = 8
SEED_MAX = 2**31 - 2
MAX_ATTEMPTS = 64  # slack on top of the registry size when walking attempts (see ScenarioGenerator.next)
INNER_TRIES = 600  # redraws of the ego profile + actor inside one draw() until the geometry rulings hold
EGO_SPEED_DELTA = 4.0  # |speed1 - speed0| of the ego profile, m/s
EGO_RAMP_S = 2.0  # the ego speed0 -> speed1 change is a linear ramp this long, s
CUT_IN_END_GAP_M = (8.0, 40.0)  # cut-in car ahead of the ego when its lane change ends (ego fastest / slowest)
LEAD_MIN_GAP_M = 1.0  # lead car: gap to the ego never below this over the clip (ruling: "above 0")
RUNNER_ARRIVAL_TOL_S = 1.0  # |runner crossing time - ego arrival time| at the conflict point

EGO_ROUTES: dict[str, tuple[str, ...]] = {
    "cut_in": ("lane_follow",),
    "red_light_runner": ("straight", "turn_left", "turn_right"),
    "stalled_car": ("lane_follow", "lane_change_left", "lane_change_right"),
    "normal_traffic": ("lane_follow",),
}
MANEUVER = {"cut_in": "lane_change", "red_light_runner": "cross", "stalled_car": "hold", "normal_traffic": "follow"}
ROLE = {"cut_in": "cut_in_car", "red_light_runner": "runner", "stalled_car": "stalled", "normal_traffic": "lead"}

# Grid every float is rounded to, by field name (the hash input must not carry float noise).
FAMILY_MIN_TRAFFIC: dict[str, int] = {"cut_in": 2, "red_light_runner": 0, "stalled_car": 0, "normal_traffic": 0}
STEPS: dict[str, float] = {
    "tod_h": 0.25, "duration_s": 0.5,
    "speed0_mps": 0.5, "speed1_mps": 0.5, "speed_change_t_s": 0.5, "route_t_s": 0.5,
    "s0_m": 0.5, "d0_m": 0.1, "d1_m": 0.1, "trigger_t_s": 0.5, "maneuver_s": 0.5,
}

# Inclusive bounds. Keys are dotted paths into the scenario; ``family:`` scopes a key to one family.
BOUNDS: dict[str, tuple[float, float]] = {
    "tod_h": (0.0, 23.75),
    "duration_s": (30.0, 60.0),
    "spawn_seed": (1, SEED_MAX),
    "traffic": (0, TRAFFIC_MAX),
    "ego.speed0_mps": (5.0, 30.0),
    "ego.speed1_mps": (5.0, 30.0),
    "ego.speed_change_t_s": (0.0, 20.0),
    "ego.route_t_s": (0.0, 10.0),
    # cut-in: next-lane car (2.8-4.0 m off centre) lands within 0.5 m of the ego lane centre, 10-30 m ahead
    "cut_in:traffic": (FAMILY_MIN_TRAFFIC["cut_in"], TRAFFIC_MAX),
    "cut_in:actors.0.s0_m": (10.0, 30.0),
    "cut_in:actors.0.d0_m": (2.8, 4.0),
    "cut_in:actors.0.d1_m": (0.0, 0.5),
    "cut_in:actors.0.speed0_mps": (3.0, 30.0),
    "cut_in:actors.0.speed1_mps": (2.0, 30.0),
    "cut_in:actors.0.trigger_t_s": (2.0, 12.0),
    "cut_in:actors.0.maneuver_s": (1.5, 4.0),
    # red-light runner: starts 15-40 m to the side, crosses the ego path 15-60 m ahead
    "red_light_runner:actors.0.s0_m": (15.0, 60.0),
    "red_light_runner:actors.0.d0_m": (15.0, 40.0),
    "red_light_runner:actors.0.d1_m": (15.0, 40.0),
    "red_light_runner:actors.0.speed0_mps": (8.0, 18.0),
    "red_light_runner:actors.0.trigger_t_s": (0.0, 10.0),
    "red_light_runner:actors.0.maneuver_s": (1.5, 10.0),
    # stalled car: stationary, 40-150 m ahead, from in-lane to the shoulder
    "stalled_car:actors.0.s0_m": (40.0, 150.0),
    "stalled_car:actors.0.d0_m": (0.0, 3.0),
    "stalled_car:actors.0.d1_m": (0.0, 3.0),
    "stalled_car:actors.0.speed0_mps": (0.0, 0.0),
    "stalled_car:actors.0.speed1_mps": (0.0, 0.0),
    "stalled_car:actors.0.trigger_t_s": (0.0, 0.0),
    "stalled_car:actors.0.maneuver_s": (0.0, 0.0),
    # normal traffic: one lead car in lane
    "normal_traffic:actors.0.s0_m": (20.0, 80.0),
    "normal_traffic:actors.0.d0_m": (0.0, 0.5),
    "normal_traffic:actors.0.d1_m": (0.0, 0.5),
    "normal_traffic:actors.0.speed0_mps": (3.0, 30.0),
    "normal_traffic:actors.0.speed1_mps": (3.0, 30.0),
    "normal_traffic:actors.0.trigger_t_s": (0.0, 20.0),
    "normal_traffic:actors.0.maneuver_s": (2.0, 10.0),
}
CUT_IN_REL_SPEED = (-6.0, 1.0)  # cut-in car speed minus ego speed0, m/s
CUT_IN_MAX_BRAKE = 4.0  # speed0 - speed1 after the cut, m/s


class ScenarioSpaceExhausted(RuntimeError):
    """No new scenario was found within ``len(registry.hashes) + MAX_ATTEMPTS`` draws (all already registered)."""


class DuplicateScenario(ValueError):
    """The scenario's hash is already in the registry."""


class RegistryError(ValueError):
    """The registry file is corrupt or not a scenario registry."""


def _q(value: float, step: float) -> float:
    return round(round(float(value) / step) * step, 6)


def _qk(value: float, name: str) -> float:
    return _q(value, STEPS[name])


def _norm(obj: Any) -> Any:
    """Numbers normalised for hashing: 3.0 -> 3, -0.0 -> 0 (so 3 and 3.0 are one scenario); bool, NaN and inf are kept."""
    if isinstance(obj, dict):
        return {k: _norm(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_norm(v) for v in obj]
    if isinstance(obj, float) and math.isfinite(obj) and obj.is_integer():
        return int(obj)
    return obj


def canonical_json(scenario: Mapping[str, Any]) -> str:
    return json.dumps(_norm(scenario), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def scenario_hash(scenario: Mapping[str, Any]) -> str:
    """16 hex chars of sha256 over the canonical JSON of every field of the scenario."""
    return hashlib.sha256(canonical_json(scenario).encode("ascii")).hexdigest()[:16]


# ---- buckets -------------------------------------------------------------------------------------
TOD_BUCKETS = ("night", "dawn_dusk", "day")
DENSITY_BUCKETS = ("none", "low", "mid", "high")
SPEED_BUCKETS = ("slow", "mid", "fast")


def tod_bucket(hour: float) -> str:
    if hour >= 21.0 or hour < 5.0:
        return "night"
    return "day" if 8.0 <= hour < 17.0 else "dawn_dusk"


def density_bucket(traffic: int) -> str:
    if traffic <= 0:
        return "none"
    return "low" if traffic <= 2 else ("mid" if traffic <= 4 else "high")


def speed_bucket(v: float) -> str:
    return "slow" if v < 10.0 else ("mid" if v < 18.0 else "fast")


def bucket_of(scenario: Mapping[str, Any]) -> str:
    return "|".join((
        str(scenario["map"]),
        tod_bucket(float(scenario["tod_h"])),
        str(scenario["weather"]),
        density_bucket(int(scenario["traffic"])),
        speed_bucket(float(scenario["ego"]["speed0_mps"])),
    ))


def bucket_universe(maps: Sequence[str], family: str | None = None, max_traffic: int = TRAFFIC_MAX) -> int:
    """Buckets a family can reach for this map pool (duplicate maps count once).

    With a ``family`` only the traffic densities it can produce count: cut-in has at least 2 cars, so its "none"
    buckets are unreachable and are left out; ``max_traffic`` limits the high densities too. ``family=None`` is
    the full product (every density).
    """
    n_maps = len(set(str(m) for m in maps))
    if family is None:
        densities = set(DENSITY_BUCKETS)
    else:
        densities = {density_bucket(t) for t in range(FAMILY_MIN_TRAFFIC[family], int(max_traffic) + 1)}
    return n_maps * len(TOD_BUCKETS) * len(WEATHERS) * len(densities) * len(SPEED_BUCKETS)


# ---- ego model and geometry ----------------------------------------------------------------------
def ego_position(ego: Mapping[str, Any], t: float) -> float:
    """Distance the ego has driven at ``t`` s: speed0 until ``speed_change_t_s``, a linear ramp over ``EGO_RAMP_S``, then speed1."""
    v0, v1, tc = float(ego["speed0_mps"]), float(ego["speed1_mps"]), float(ego["speed_change_t_s"])
    if t <= tc:
        return v0 * t
    u = min(t - tc, EGO_RAMP_S)
    return v0 * tc + v0 * u + (v1 - v0) * u * u / (2.0 * EGO_RAMP_S) + v1 * max(0.0, t - tc - EGO_RAMP_S)


def ego_arrival_time(ego: Mapping[str, Any], distance: float) -> float:
    """When the ego (``ego_position``) has driven ``distance`` m. Speeds are >= 5 m/s, so the position is increasing."""
    lo, hi = 0.0, 400.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if ego_position(ego, mid) < distance:
            lo = mid
        else:
            hi = mid
    return hi


def _ego_clamp(scenario: Mapping[str, Any]) -> tuple[float, float]:
    e = scenario["ego"]
    return min(e["speed0_mps"], e["speed1_mps"]), max(e["speed0_mps"], e["speed1_mps"])


def _gap_extremes(a: Mapping[str, Any], v_ego: float, t_end: float) -> float:
    """Smallest of ``s_actor(t) - v_ego * t`` over [0, t_end]; s is piecewise quadratic, so the ends, the maneuver breakpoints and the ramp vertex suffice."""
    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])
    times = [0.0, t_end, t0, t0 + dur]
    v0, v1 = float(a["speed0_mps"]), float(a["speed1_mps"])
    if dur > 0.0 and v1 != v0:
        times.append(t0 + dur * (v_ego - v0) / (v1 - v0))
    return min(actor_track(a, t)[0] - v_ego * t for t in times if 0.0 <= t <= t_end)


def _runner_cross_time(a: Mapping[str, Any]) -> float:
    """The runner is on the ego path (lateral offset 0) half way through its crossing: d goes from side*d0 to -side*d1, d1 == d0."""
    return float(a["trigger_t_s"]) + float(a["maneuver_s"]) / 2.0


def geometry_problems(scenario: Mapping[str, Any]) -> list[str]:
    """The GVD geometry rulings for a structurally valid scenario (see the module docstring)."""
    fam, a = scenario["family"], scenario["actors"][0]
    out: list[str] = []
    if fam == "cut_in":
        vmin, vmax = _ego_clamp(scenario)
        t_end = float(a["trigger_t_s"]) + float(a["maneuver_s"])
        end_s = actor_track(a, t_end)[0]
        lo, hi = CUT_IN_END_GAP_M
        if a["s0_m"] < 0.0:
            out.append(f"cut_in:gap starts behind the ego (s0 {a['s0_m']})")
        if _gap_extremes(a, vmax, t_end) < 0.0:
            out.append(f"cut_in:gap car falls behind the ego during the lane change (ego at {vmax} m/s)")
        if end_s - vmax * t_end < lo - 1e-9:
            out.append(f"cut_in:gap {end_s - vmax * t_end:.2f} m ahead at the end of the lane change, below {lo} (ego at {vmax} m/s)")
        if end_s - vmin * t_end > hi + 1e-9:
            out.append(f"cut_in:gap {end_s - vmin * t_end:.2f} m ahead at the end of the lane change, above {hi} (ego at {vmin} m/s)")
    elif fam == "normal_traffic":
        _vmin, vmax = _ego_clamp(scenario)
        g = _gap_extremes(a, vmax, float(scenario["duration_s"]))
        if g < LEAD_MIN_GAP_M - 1e-9:
            out.append(f"normal_traffic:gap lead gap falls to {g:.2f} m (< {LEAD_MIN_GAP_M}) within the clip (ego at {vmax} m/s)")
    elif fam == "red_light_runner":
        dt = _runner_cross_time(a) - ego_arrival_time(scenario["ego"], float(a["s0_m"]))
        if abs(dt) > RUNNER_ARRIVAL_TOL_S + 1e-9:
            out.append(f"red_light_runner:arrival runner crosses {dt:+.2f} s from the ego's arrival (limit +-{RUNNER_ARRIVAL_TOL_S} s)")
    return out


# ---- validation ----------------------------------------------------------------------------------
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if obj is None:
            return None
        if isinstance(obj, list):
            i = int(part)
            obj = obj[i] if i < len(obj) else None
        else:
            obj = obj.get(part) if isinstance(obj, dict) else None
    return obj


def validate(
    scenario: Any,
    *,
    maps: Iterable[str] | None = None,
    max_traffic: int = TRAFFIC_MAX,
    geometry: bool = False,
) -> list[str]:
    """Every problem found (empty list: valid); malformed input is a problem, never an exception.

    Bounds are inclusive. ``maps=None`` skips the map-pool check. ``geometry=True`` adds the GVD geometry rulings.
    """
    try:
        problems = _validate(scenario, maps, max_traffic)
        if geometry and not problems:
            problems = geometry_problems(scenario)
        return problems
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        return [f"malformed scenario ({type(exc).__name__}: {exc})"]


def _validate(scenario: Any, maps: Iterable[str] | None, max_traffic: int) -> list[str]:
    if not isinstance(scenario, dict):
        return [f"scenario is a {type(scenario).__name__}, not a dict"]
    problems: list[str] = []
    fam = scenario.get("family")
    if not isinstance(fam, str) or fam not in FAMILIES:
        return [f"family {fam!r} not in {FAMILIES}"]
    if type(scenario.get("schema")) is not int or scenario.get("schema") != SCHEMA:
        problems.append(f"schema {scenario.get('schema')!r} != {SCHEMA}")
    name = scenario.get("map")
    if not isinstance(name, str) or not name or (maps is not None and name not in tuple(maps)):
        problems.append(f"map {name!r} not in the pool")
    if not isinstance(scenario.get("weather"), str) or scenario.get("weather") not in WEATHERS:
        problems.append(f"weather {scenario.get('weather')!r} not in {WEATHERS}")
    kind = scenario.get("spawn_kind")
    if kind is not None and (not isinstance(kind, str) or kind not in SPAWN_KINDS):
        problems.append(f"spawn_kind {kind!r} not in {SPAWN_KINDS}")
    ego = scenario.get("ego")
    if not isinstance(ego, dict):
        problems.append(f"ego {ego!r} is not a dict")
        ego = {}
    elif not isinstance(ego.get("route"), str) or ego.get("route") not in EGO_ROUTES[fam]:
        problems.append(f"ego.route {ego.get('route')!r} not in {EGO_ROUTES[fam]}")
    actors = scenario.get("actors")
    a: dict[str, Any] = {}
    if not isinstance(actors, list) or len(actors) != 1:
        problems.append("actors must be a list of exactly one motion")
    elif not isinstance(actors[0], dict):
        problems.append(f"actors.0 {actors[0]!r} is not a dict")
    else:
        a = actors[0]
        if a.get("role") != ROLE[fam] or a.get("maneuver") != MANEUVER[fam]:
            problems.append(f"actors.0 role/maneuver {a.get('role')!r}/{a.get('maneuver')!r} wrong for {fam}")
        if type(a.get("side")) is not int or a.get("side") not in (-1, 1):
            problems.append(f"actors.0.side {a.get('side')!r} not in (-1, 1)")
    for key, (lo, hi) in BOUNDS.items():
        scope, _, path = key.rpartition(":")
        if scope and scope != fam:
            continue
        val = _get(scenario, path)
        field = path.rsplit(".", 1)[-1]
        if not _is_num(val) or val != val:
            problems.append(f"{key} {val!r} missing or not a number")
        elif val < lo or val > hi:
            problems.append(f"{key} {val} outside [{lo}, {hi}]")
        elif field in ("traffic", "spawn_seed") and type(val) is not int:
            problems.append(f"{key} {val!r} must be an int")
        elif field in STEPS and abs(val / STEPS[field] - round(val / STEPS[field])) * STEPS[field] > 1e-6:
            problems.append(f"{key} {val} is off the {STEPS[field]} grid")
    traffic = scenario.get("traffic")
    if _is_num(traffic) and traffic > max_traffic:
        problems.append(f"traffic {traffic} above max_traffic {max_traffic}")
    sp0 = ego.get("speed0_mps")
    if fam == "cut_in" and _is_num(sp0) and all(_is_num(a.get(k)) for k in ("speed0_mps", "speed1_mps")):
        rel = a["speed0_mps"] - sp0
        if rel < CUT_IN_REL_SPEED[0] - 1e-9 or rel > CUT_IN_REL_SPEED[1] + 1e-9:
            problems.append(f"cut_in:rel_speed {rel} outside {CUT_IN_REL_SPEED}")
        if a["speed1_mps"] > a["speed0_mps"] or a["speed0_mps"] - a["speed1_mps"] > CUT_IN_MAX_BRAKE:
            problems.append("cut_in:brake speed1 must be in [speed0-4, speed0]")
    if fam == "red_light_runner" and a.get("d1_m") != a.get("d0_m"):
        problems.append("red_light_runner:d1_m must equal d0_m (it exits as far on the other side)")
    if fam == "stalled_car" and a.get("d1_m") != a.get("d0_m"):
        problems.append("stalled_car:d1_m must equal d0_m")
    return problems


# ---- generator -----------------------------------------------------------------------------------
class ScenarioGenerator:
    """Seeded scenario stream. ``draw`` is pure; ``next`` resamples around registered hashes.

    ``families`` the generator cannot serve are dropped and listed in ``skipped_families``: today that is cut-in
    when ``max_traffic < 2`` (a cut-in always has at least 2 traffic cars). If none is left the constructor raises.
    """

    def __init__(
        self,
        seed: int,
        maps: Iterable[str] | str,
        families: Iterable[str] = FAMILIES,
        max_traffic: int = 6,
        min_s: float = 30.0,
        max_s: float = 60.0,
    ) -> None:
        if type(seed) is not int:
            raise ValueError(f"seed must be an int, not {seed!r}")
        if type(max_traffic) is not int or not (0 <= max_traffic <= TRAFFIC_MAX):
            raise ValueError(f"max_traffic must be an int in 0..{TRAFFIC_MAX}, not {max_traffic!r}")
        self.seed = seed
        self.max_traffic = max_traffic
        maps = (maps,) if isinstance(maps, str) else tuple(maps)
        if not all(isinstance(m, str) for m in maps):
            raise ValueError(f"maps must be strings, got {maps!r}")
        self.maps = tuple(dict.fromkeys(m for m in maps if m))
        if not self.maps:
            raise ValueError("scenario generator needs at least one map")
        wanted = tuple(families)
        bad = [f for f in wanted if f not in FAMILIES]
        if bad or not wanted:
            raise ValueError(f"unknown or empty families {bad or wanted}; choose from {FAMILIES}")
        self.skipped_families = tuple(f for f in wanted if FAMILY_MIN_TRAFFIC[f] > self.max_traffic)
        self.families = tuple(f for f in wanted if f not in self.skipped_families)
        if not self.families:
            need = ", ".join(f"{f} needs >= {FAMILY_MIN_TRAFFIC[f]} traffic cars" for f in self.skipped_families)
            raise ValueError(f"no family can run with max_traffic={max_traffic}: {need}")
        self.min_s, self.max_s = float(min_s), float(max_s)
        lo, hi = BOUNDS["duration_s"]
        if not (lo <= self.min_s <= self.max_s <= hi):
            raise ValueError(f"clip length range {min_s}-{max_s} s must sit inside {lo}-{hi}")
        step = STEPS["duration_s"]
        self._k_lo = math.ceil(self.min_s / step)
        self._k_hi = math.floor(self.max_s / step)
        if self._k_lo > self._k_hi:
            raise ValueError(f"no {step} s grid point inside the clip length range {min_s}-{max_s} s")

    def rng(self, index: int, attempt: int = 0) -> random.Random:
        for name, v in (("index", index), ("attempt", attempt)):
            if type(v) is not int:
                raise TypeError(f"{name} must be an int, not {v!r}")
        return random.Random(f"gvd-scenario:{self.seed}:{index}:{attempt}")

    def draw(self, index: int, attempt: int = 0) -> dict[str, Any]:
        rng = self.rng(index, attempt)
        fam = rng.choice(self.families)
        map_name = rng.choice(self.maps)
        weather = rng.choices(WEATHERS, weights=WEATHER_WEIGHTS)[0]
        tod = _qk(rng.uniform(*BOUNDS["tod_h"]), "tod_h")
        duration = _qk(rng.randint(self._k_lo, self._k_hi) * STEPS["duration_s"], "duration_s")
        spawn_seed = rng.randrange(1, SEED_MAX + 1)
        traffic = rng.randint(FAMILY_MIN_TRAFFIC[fam], self.max_traffic)
        deck = map_name == DECK_MAP
        if fam == "cut_in":
            spawn_kind = "highway" if deck else None
        elif fam == "red_light_runner":
            spawn_kind = "city"
        elif fam == "stalled_car":
            spawn_kind = rng.choice(("city", "highway")) if deck else "city"
        else:
            spawn_kind = None
        side = rng.choice((-1, 1))
        for _ in range(INNER_TRIES):
            v0 = _qk(rng.uniform(*BOUNDS["ego.speed0_mps"]), "speed0_mps")
            v1 = _qk(min(30.0, max(5.0, v0 + rng.uniform(-EGO_SPEED_DELTA, EGO_SPEED_DELTA))), "speed1_mps")
            change_t = _qk(rng.uniform(*BOUNDS["ego.speed_change_t_s"]), "speed_change_t_s")
            route = rng.choice(EGO_ROUTES[fam])
            route_t = 0.0 if route in ("lane_follow", "straight") else _qk(rng.uniform(1.0, 10.0), "route_t_s")
            ego = {"route": route, "route_t_s": route_t, "speed0_mps": v0, "speed1_mps": v1, "speed_change_t_s": change_t}
            actor = getattr(self, f"_actor_{fam}")(rng, side, ego, duration)
            if actor is not None:
                break
        else:
            raise RuntimeError(f"no {fam} scenario satisfies the geometry rulings after {INNER_TRIES} tries (index {index})")
        return {
            "schema": SCHEMA,
            "family": fam,
            "map": map_name,
            "spawn_seed": spawn_seed,
            "spawn_kind": spawn_kind,
            "tod_h": tod,
            "weather": weather,
            "traffic": traffic,
            "duration_s": duration,
            "ego": ego,
            "actors": [actor],
        }

    @staticmethod
    def _u(rng: random.Random, key: str, name: str) -> float:
        lo, hi = BOUNDS[key]
        return _qk(rng.uniform(lo, hi), name)

    def _actor_cut_in(self, rng: random.Random, side: int, ego: dict[str, Any], duration: float) -> dict[str, Any] | None:
        k = "cut_in:actors.0."
        v0 = _qk(min(30.0, max(3.0, ego["speed0_mps"] + rng.uniform(*CUT_IN_REL_SPEED))), "speed0_mps")
        v1 = _qk(max(2.0, v0 - rng.uniform(0.0, CUT_IN_MAX_BRAKE)), "speed1_mps")
        actor = {
            "role": ROLE["cut_in"], "maneuver": MANEUVER["cut_in"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"),
            "d0_m": self._u(rng, k + "d0_m", "d0_m"),
            "d1_m": self._u(rng, k + "d1_m", "d1_m"),
            "speed0_mps": v0, "speed1_mps": v1,
            "trigger_t_s": self._u(rng, k + "trigger_t_s", "trigger_t_s"),
            "maneuver_s": self._u(rng, k + "maneuver_s", "maneuver_s"),
        }
        probe = {"family": "cut_in", "ego": ego, "actors": [actor], "duration_s": duration}
        return None if geometry_problems(probe) else actor

    def _actor_red_light_runner(self, rng: random.Random, side: int, ego: dict[str, Any], duration: float) -> dict[str, Any] | None:
        k = "red_light_runner:actors.0."
        s0 = self._u(rng, k + "s0_m", "s0_m")
        d0 = self._u(rng, k + "d0_m", "d0_m")
        v0 = self._u(rng, k + "speed0_mps", "speed0_mps")
        lo_s, hi_s = BOUNDS[k + "maneuver_s"]
        span = _qk(min(hi_s, max(lo_s, 2.0 * d0 / v0)), "maneuver_s")
        # trigger times on the grid for which the runner is on the ego path within +-RUNNER_ARRIVAL_TOL_S of the ego's arrival
        t_ego = ego_arrival_time(ego, s0)
        lo_t, hi_t = BOUNDS[k + "trigger_t_s"]
        step = STEPS["trigger_t_s"]
        ok = [
            _qk(i * step, "trigger_t_s") for i in range(int(round(lo_t / step)), int(round(hi_t / step)) + 1)
            if abs(i * step + span / 2.0 - t_ego) <= RUNNER_ARRIVAL_TOL_S - 1e-9
        ]
        if not ok:
            return None
        return {
            "role": ROLE["red_light_runner"], "maneuver": MANEUVER["red_light_runner"], "side": side,
            "s0_m": s0, "d0_m": d0, "d1_m": d0, "speed0_mps": v0,
            "trigger_t_s": rng.choice(ok), "maneuver_s": span,
        }

    def _actor_stalled_car(self, rng: random.Random, side: int, ego: dict[str, Any], duration: float) -> dict[str, Any] | None:
        k = "stalled_car:actors.0."
        d = self._u(rng, k + "d0_m", "d0_m")
        return {
            "role": ROLE["stalled_car"], "maneuver": MANEUVER["stalled_car"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"), "d0_m": d, "d1_m": d,
            "speed0_mps": 0.0, "speed1_mps": 0.0, "trigger_t_s": 0.0, "maneuver_s": 0.0,
        }

    def _actor_normal_traffic(self, rng: random.Random, side: int, ego: dict[str, Any], duration: float) -> dict[str, Any] | None:
        k = "normal_traffic:actors.0."
        v0 = _qk(min(30.0, max(3.0, ego["speed0_mps"] + rng.uniform(-3.0, 3.0))), "speed0_mps")
        v1 = _qk(min(30.0, max(3.0, v0 + rng.uniform(-3.0, 3.0))), "speed1_mps")
        actor = {
            "role": ROLE["normal_traffic"], "maneuver": MANEUVER["normal_traffic"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"),
            "d0_m": self._u(rng, k + "d0_m", "d0_m"),
            "d1_m": self._u(rng, k + "d1_m", "d1_m"),
            "speed0_mps": v0, "speed1_mps": v1,
            "trigger_t_s": self._u(rng, k + "trigger_t_s", "trigger_t_s"),
            "maneuver_s": self._u(rng, k + "maneuver_s", "maneuver_s"),
        }
        probe = {"family": "normal_traffic", "ego": ego, "actors": [actor], "duration_s": duration}
        return None if geometry_problems(probe) else actor

    def next(self, index: int, registry: "Registry") -> dict[str, Any]:
        """The first draw for ``index`` (attempts 0, 1, ...) whose hash is not registered.

        Attempts are per clip: a registry that already holds the first k attempts of this (seed, index) from earlier
        sessions just means the walk starts counting at k. It gives up only after more attempts than the registry has
        hashes plus ``MAX_ATTEMPTS`` (more attempts than hashes means draws repeat: a degenerate space).
        Each skipped draw is counted in ``registry.rejected``. Does not register the result.
        """
        limit = len(registry.hashes) + MAX_ATTEMPTS
        for attempt in range(limit):
            sc = self.draw(index, attempt)
            if scenario_hash(sc) not in registry.hashes:
                return sc
            registry.rejected += 1
        raise ScenarioSpaceExhausted(f"index {index}: {limit} draws were all already registered")


# ---- registry and coverage -----------------------------------------------------------------------
REGISTRY_KIND = "gvd_scenario_registry"
_HASH_RE = re.compile(r"[0-9a-f]{16}")


def _valid_bucket_key(key: Any) -> bool:
    """``map|tod|weather|density|speed`` with every part from its vocabulary (the map may itself hold ``|``)."""
    if not isinstance(key, str):
        return False
    parts = key.rsplit("|", 4)
    return (
        len(parts) == 5 and bool(parts[0]) and parts[1] in TOD_BUCKETS and parts[2] in WEATHERS
        and parts[3] in DENSITY_BUCKETS and parts[4] in SPEED_BUCKETS
    )


class Registry:
    """Hashes of every accepted scenario plus the per-family, per-bucket coverage counts."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        self.hashes: set[str] = set()
        self.coverage: dict[str, dict[str, int]] = {}
        self.accepted = 0
        self.rejected = 0

    def add(self, scenario: Mapping[str, Any]) -> str:
        """Register ``scenario``. All checks and every value that can fail are computed first, so a failure changes nothing."""
        h = scenario_hash(scenario)
        if h in self.hashes:
            raise DuplicateScenario(h)
        problems = validate(scenario, maps=None)
        if problems:
            raise ValueError(f"cannot register an invalid scenario: {problems[:3]}")
        family, key = str(scenario["family"]), bucket_of(scenario)
        fam = self.coverage.setdefault(family, {})
        fam[key] = fam.get(key, 0) + 1
        self.hashes.add(h)
        self.accepted += 1
        return h

    def report(self, maps: Sequence[str], max_traffic: int = TRAFFIC_MAX) -> dict[str, dict[str, Any]]:
        """Per family: scenarios counted, reachable buckets covered, reachable buckets total (``bucket_universe``), fraction."""
        pool = set(str(m) for m in maps)
        out: dict[str, dict[str, Any]] = {}
        for fam in FAMILIES:
            buckets = self.coverage.get(fam, {})
            total = bucket_universe(maps, fam, max_traffic)
            reachable = {d for d in (density_bucket(t) for t in range(FAMILY_MIN_TRAFFIC[fam], int(max_traffic) + 1))}
            covered = sum(1 for k in buckets if k.rsplit("|", 4)[0] in pool and k.rsplit("|", 4)[3] in reachable)
            out[fam] = {
                "count": sum(buckets.values()),
                "covered": covered,
                "total": total,
                "fraction": round(covered / total, 6) if total else 0.0,
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": REGISTRY_KIND,
            "schema": SCHEMA,
            "accepted": self.accepted,
            "rejected_duplicates": self.rejected,
            "hashes": sorted(self.hashes),
            "coverage": {f: dict(sorted(b.items())) for f, b in sorted(self.coverage.items())},
        }

    def save(self, path: Path | str | None = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("registry has no path")
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> "Registry":
        """The registry at ``path``; an absent file is a new empty one, a bad file raises ``RegistryError``."""
        reg = cls(path)
        p = Path(path)
        if not p.exists():
            return reg
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or doc.get("kind") != REGISTRY_KIND or type(doc.get("schema")) is not int or doc.get("schema") != SCHEMA:
                raise RegistryError(f"{p}: not a schema-{SCHEMA} scenario registry")
            hashes = doc["hashes"]
            if not isinstance(hashes, list) or not all(isinstance(h, str) and _HASH_RE.fullmatch(h) for h in hashes):
                raise RegistryError(f"{p}: hashes must be 16 lowercase hex characters each")
            coverage = doc["coverage"]
            if not isinstance(coverage, dict):
                raise RegistryError(f"{p}: coverage must be an object")
            for fam, buckets in coverage.items():
                if fam not in FAMILIES or not isinstance(buckets, dict):
                    raise RegistryError(f"{p}: unknown family {fam!r} in coverage")
                for key, n in buckets.items():
                    if type(n) is not int or n < 1 or not _valid_bucket_key(key):
                        raise RegistryError(f"{p}: bad coverage entry {fam}/{key!r} = {n!r}")
            accepted, rejected = doc["accepted"], doc.get("rejected_duplicates", 0)
            if type(accepted) is not int or type(rejected) is not int or accepted < 0 or rejected < 0:
                raise RegistryError(f"{p}: accepted and rejected_duplicates must be non-negative ints")
            reg.hashes = set(hashes)
            reg.coverage = {str(f): {str(k): int(v) for k, v in b.items()} for f, b in coverage.items()}
            reg.accepted, reg.rejected = accepted, rejected
            if len(reg.hashes) != len(hashes):
                raise RegistryError(f"{p}: duplicate hashes")
        except RegistryError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RegistryError(f"{p}: unreadable scenario registry ({type(exc).__name__}: {exc})") from exc
        if len(reg.hashes) != reg.accepted or sum(sum(b.values()) for b in reg.coverage.values()) != reg.accepted:
            raise RegistryError(f"{p}: hashes, coverage and accepted disagree")
        return reg


# ---- kinematic reference -------------------------------------------------------------------------
def _speed_and_dist(a: Mapping[str, Any], t: float) -> tuple[float, float]:
    """Speed and distance travelled at ``t``: speed0 until the trigger, a linear ramp to speed1 over the maneuver."""
    v0, v1 = float(a["speed0_mps"]), float(a["speed1_mps"])
    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])
    if t <= t0:
        return v0, v0 * max(t, 0.0)
    if dur <= 0.0 or t >= t0 + dur:
        end_ramp = v0 * t0 + (v0 + v1) / 2.0 * dur
        return v1, end_ramp + v1 * (t - t0 - dur)
    u = t - t0
    v = v0 + (v1 - v0) * u / dur
    return v, v0 * t0 + (v0 + v) / 2.0 * u


def actor_track(actor: Mapping[str, Any], t: float) -> tuple[float, float, float]:
    """(s, d, speed) of the actor at time ``t`` s, in the road frame of the ego start (s ahead, d right-positive).

    lane_change and follow: d goes from side*d0 to side*d1 (smoothstep) between trigger and trigger+maneuver_s.
    cross: s stays at the conflict point and d goes linearly from side*d0 to -side*d1 (the other side of the ego path).
    hold: nothing moves.
    """
    if not _is_num(t) or not math.isfinite(t):
        raise ValueError(f"actor_track needs a finite time, got {t!r}")
    side = int(actor["side"])
    d0, d1 = float(actor["d0_m"]), float(actor["d1_m"])
    t0, dur = float(actor["trigger_t_s"]), float(actor["maneuver_s"])
    m = actor["maneuver"]
    u = 1.0 if dur <= 0.0 else min(1.0, max(0.0, (t - t0) / dur))
    if m == "cross":
        return float(actor["s0_m"]), side * d0 + (-side * d1 - side * d0) * u, float(actor["speed0_mps"])
    speed, dist = _speed_and_dist(actor, t)
    s = float(actor["s0_m"]) + (0.0 if m == "hold" else dist)
    smooth = u * u * (3.0 - 2.0 * u)
    return s, side * d0 + (side * d1 - side * d0) * smooth, speed


def ego_speed(scenario: Mapping[str, Any]) -> tuple[float, float]:
    """(slowest, fastest) of the ego speed profile: what the collector's speed clamp gets."""
    e = scenario["ego"]
    return min(e["speed0_mps"], e["speed1_mps"]), max(e["speed0_mps"], e["speed1_mps"])


def scenario_doc(scenario: Mapping[str, Any], *, seed: int, index: int, attempt: int | None = None) -> dict[str, Any]:
    """What ``scenario.json`` holds beside a recording."""
    return {
        "kind": "gvd_scenario",
        "schema": SCHEMA,
        "hash": scenario_hash(scenario),
        "bucket": bucket_of(scenario),
        "provenance": {"seed": int(seed), "index": int(index), "attempt": attempt},
        "scenario": dict(scenario),
    }
