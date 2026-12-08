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
import os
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
MAX_ATTEMPTS = 64

EGO_ROUTES: dict[str, tuple[str, ...]] = {
    "cut_in": ("lane_follow",),
    "red_light_runner": ("straight", "turn_left", "turn_right"),
    "stalled_car": ("lane_follow", "lane_change_left", "lane_change_right"),
    "normal_traffic": ("lane_follow",),
}
MANEUVER = {"cut_in": "lane_change", "red_light_runner": "cross", "stalled_car": "hold", "normal_traffic": "follow"}
ROLE = {"cut_in": "cut_in_car", "red_light_runner": "runner", "stalled_car": "stalled", "normal_traffic": "lead"}

# Grid every float is rounded to, by field name (the hash input must not carry float noise).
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
    "cut_in:traffic": (2, TRAFFIC_MAX),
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
    "red_light_runner:actors.0.speed1_mps": (8.0, 18.0),
    "red_light_runner:actors.0.trigger_t_s": (0.0, 12.0),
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
    """``MAX_ATTEMPTS`` consecutive draws were all already registered."""


class DuplicateScenario(ValueError):
    """The scenario's hash is already in the registry."""


class RegistryError(ValueError):
    """The registry file is corrupt or not a scenario registry."""


def _q(value: float, step: float) -> float:
    return round(round(float(value) / step) * step, 6)


def _qk(value: float, name: str) -> float:
    return _q(value, STEPS[name])


def canonical_json(scenario: Mapping[str, Any]) -> str:
    return json.dumps(scenario, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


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


def bucket_universe(maps: Sequence[str]) -> int:
    """Buckets one family can fall in, for this map pool."""
    return len(tuple(maps)) * len(TOD_BUCKETS) * len(WEATHERS) * len(DENSITY_BUCKETS) * len(SPEED_BUCKETS)


# ---- validation ----------------------------------------------------------------------------------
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


def validate(scenario: Mapping[str, Any], *, maps: Iterable[str], max_traffic: int = TRAFFIC_MAX) -> list[str]:
    """Every problem found (empty list: valid). Bounds are inclusive."""
    problems: list[str] = []
    fam = scenario.get("family")
    if fam not in FAMILIES:
        return [f"family {fam!r} not in {FAMILIES}"]
    if scenario.get("schema") != SCHEMA:
        problems.append(f"schema {scenario.get('schema')!r} != {SCHEMA}")
    if scenario.get("map") not in tuple(maps):
        problems.append(f"map {scenario.get('map')!r} not in the pool")
    if scenario.get("weather") not in WEATHERS:
        problems.append(f"weather {scenario.get('weather')!r} not in {WEATHERS}")
    kind = scenario.get("spawn_kind")
    if kind is not None and kind not in SPAWN_KINDS:
        problems.append(f"spawn_kind {kind!r} not in {SPAWN_KINDS}")
    ego = scenario.get("ego") or {}
    if ego.get("route") not in EGO_ROUTES[fam]:
        problems.append(f"ego.route {ego.get('route')!r} not in {EGO_ROUTES[fam]}")
    actors = scenario.get("actors")
    if not isinstance(actors, list) or len(actors) != 1:
        problems.append("actors must be a list of exactly one motion")
    else:
        a = actors[0]
        if a.get("role") != ROLE[fam] or a.get("maneuver") != MANEUVER[fam]:
            problems.append(f"actors.0 role/maneuver {a.get('role')!r}/{a.get('maneuver')!r} wrong for {fam}")
        if a.get("side") not in (-1, 1):
            problems.append(f"actors.0.side {a.get('side')!r} not in (-1, 1)")
    for key, (lo, hi) in BOUNDS.items():
        scope, _, path = key.rpartition(":")
        if scope and scope != fam:
            continue
        val = _get(scenario, path)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or val != val:
            problems.append(f"{key} {val!r} missing or not a number")
        elif val < lo or val > hi:
            problems.append(f"{key} {val} outside [{lo}, {hi}]")
    traffic = scenario.get("traffic")
    if isinstance(traffic, (int, float)) and traffic > max_traffic:
        problems.append(f"traffic {traffic} above max_traffic {max_traffic}")
    if actors and isinstance(actors, list) and actors and isinstance(actors[0], dict):
        a = actors[0]
        if fam == "cut_in" and isinstance(ego.get("speed0_mps"), (int, float)):
            rel = a.get("speed0_mps", 0.0) - ego["speed0_mps"]
            if rel < CUT_IN_REL_SPEED[0] - 1e-9 or rel > CUT_IN_REL_SPEED[1] + 1e-9:
                problems.append(f"cut_in:rel_speed {rel} outside {CUT_IN_REL_SPEED}")
            if a.get("speed1_mps", 0.0) > a.get("speed0_mps", 0.0) or a.get("speed0_mps", 0.0) - a.get("speed1_mps", 0.0) > CUT_IN_MAX_BRAKE:
                problems.append("cut_in:brake speed1 must be in [speed0-4, speed0]")
        if fam == "red_light_runner" and a.get("d1_m") != a.get("d0_m"):
            problems.append("red_light_runner:d1_m must equal d0_m (it exits as far on the other side)")
        if fam == "stalled_car" and a.get("d1_m") != a.get("d0_m"):
            problems.append("stalled_car:d1_m must equal d0_m")
    return problems


# ---- generator -----------------------------------------------------------------------------------
class ScenarioGenerator:
    """Seeded scenario stream. ``draw`` is pure; ``next`` resamples around registered hashes."""

    def __init__(
        self,
        seed: int,
        maps: Iterable[str],
        families: Iterable[str] = FAMILIES,
        max_traffic: int = 6,
        min_s: float = 30.0,
        max_s: float = 60.0,
    ) -> None:
        self.seed = int(seed)
        self.maps = tuple(str(m) for m in maps if str(m))
        self.families = tuple(families)
        self.max_traffic = int(max_traffic)
        self.min_s, self.max_s = float(min_s), float(max_s)
        if not self.maps:
            raise ValueError("scenario generator needs at least one map")
        bad = [f for f in self.families if f not in FAMILIES]
        if bad or not self.families:
            raise ValueError(f"unknown or empty families {bad or self.families}; choose from {FAMILIES}")
        if not (0 <= self.max_traffic <= TRAFFIC_MAX):
            raise ValueError(f"max_traffic must be 0..{TRAFFIC_MAX}")
        lo, hi = BOUNDS["duration_s"]
        if not (lo <= self.min_s <= self.max_s <= hi):
            raise ValueError(f"clip length range {min_s}-{max_s} s must sit inside {lo}-{hi}")

    def rng(self, index: int, attempt: int = 0) -> random.Random:
        return random.Random(f"gvd-scenario:{self.seed}:{int(index)}:{int(attempt)}")

    def draw(self, index: int, attempt: int = 0) -> dict[str, Any]:
        rng = self.rng(index, attempt)
        fam = rng.choice(self.families)
        map_name = rng.choice(self.maps)
        weather = rng.choices(WEATHERS, weights=WEATHER_WEIGHTS)[0]
        tod = _qk(rng.uniform(*BOUNDS["tod_h"]), "tod_h")
        duration = _qk(rng.uniform(self.min_s, self.max_s), "duration_s")
        spawn_seed = rng.randrange(1, SEED_MAX + 1)
        v0 = _qk(rng.uniform(*BOUNDS["ego.speed0_mps"]), "speed0_mps")
        v1 = _qk(min(30.0, max(5.0, v0 + rng.uniform(-4.0, 4.0))), "speed1_mps")
        change_t = _qk(rng.uniform(*BOUNDS["ego.speed_change_t_s"]), "speed_change_t_s")
        route = rng.choice(EGO_ROUTES[fam])
        route_t = 0.0 if route in ("lane_follow", "straight") else _qk(rng.uniform(1.0, 10.0), "route_t_s")
        lo_t = BOUNDS["cut_in:traffic"][0] if fam == "cut_in" else 0
        traffic = rng.randint(min(lo_t, self.max_traffic), self.max_traffic)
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
        actor = getattr(self, f"_actor_{fam}")(rng, side, v0)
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
            "ego": {"route": route, "route_t_s": route_t, "speed0_mps": v0, "speed1_mps": v1, "speed_change_t_s": change_t},
            "actors": [actor],
        }

    @staticmethod
    def _u(rng: random.Random, key: str, name: str) -> float:
        lo, hi = BOUNDS[key]
        return _qk(rng.uniform(lo, hi), name)

    def _actor_cut_in(self, rng: random.Random, side: int, ego_v: float) -> dict[str, Any]:
        k = "cut_in:actors.0."
        v0 = _qk(min(30.0, max(3.0, ego_v + rng.uniform(*CUT_IN_REL_SPEED))), "speed0_mps")
        v0 = max(v0, _qk(ego_v + CUT_IN_REL_SPEED[0], "speed0_mps"))
        v1 = _qk(max(2.0, v0 - rng.uniform(0.0, CUT_IN_MAX_BRAKE)), "speed1_mps")
        return {
            "role": ROLE["cut_in"], "maneuver": MANEUVER["cut_in"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"),
            "d0_m": self._u(rng, k + "d0_m", "d0_m"),
            "d1_m": self._u(rng, k + "d1_m", "d1_m"),
            "speed0_mps": v0, "speed1_mps": v1,
            "trigger_t_s": self._u(rng, k + "trigger_t_s", "trigger_t_s"),
            "maneuver_s": self._u(rng, k + "maneuver_s", "maneuver_s"),
        }

    def _actor_red_light_runner(self, rng: random.Random, side: int, ego_v: float) -> dict[str, Any]:
        k = "red_light_runner:actors.0."
        s0 = self._u(rng, k + "s0_m", "s0_m")
        d0 = self._u(rng, k + "d0_m", "d0_m")
        v0 = self._u(rng, k + "speed0_mps", "speed0_mps")
        v1 = _qk(min(18.0, max(8.0, v0 + rng.uniform(-2.0, 2.0))), "speed1_mps")
        span = _qk(min(10.0, max(1.5, 2.0 * d0 / v0)), "maneuver_s")
        margin = _q(rng.uniform(-1.5, 1.5), 0.5)
        lo, hi = BOUNDS[k + "trigger_t_s"]
        trigger = _qk(min(hi, max(lo, s0 / ego_v - span / 2.0 + margin)), "trigger_t_s")
        return {
            "role": ROLE["red_light_runner"], "maneuver": MANEUVER["red_light_runner"], "side": side,
            "s0_m": s0, "d0_m": d0, "d1_m": d0, "speed0_mps": v0, "speed1_mps": v1,
            "trigger_t_s": trigger, "maneuver_s": span,
        }

    def _actor_stalled_car(self, rng: random.Random, side: int, ego_v: float) -> dict[str, Any]:
        k = "stalled_car:actors.0."
        d = self._u(rng, k + "d0_m", "d0_m")
        return {
            "role": ROLE["stalled_car"], "maneuver": MANEUVER["stalled_car"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"), "d0_m": d, "d1_m": d,
            "speed0_mps": 0.0, "speed1_mps": 0.0, "trigger_t_s": 0.0, "maneuver_s": 0.0,
        }

    def _actor_normal_traffic(self, rng: random.Random, side: int, ego_v: float) -> dict[str, Any]:
        k = "normal_traffic:actors.0."
        v0 = _qk(min(30.0, max(3.0, ego_v + rng.uniform(-3.0, 3.0))), "speed0_mps")
        v1 = _qk(min(30.0, max(3.0, v0 + rng.uniform(-3.0, 3.0))), "speed1_mps")
        return {
            "role": ROLE["normal_traffic"], "maneuver": MANEUVER["normal_traffic"], "side": side,
            "s0_m": self._u(rng, k + "s0_m", "s0_m"),
            "d0_m": self._u(rng, k + "d0_m", "d0_m"),
            "d1_m": self._u(rng, k + "d1_m", "d1_m"),
            "speed0_mps": v0, "speed1_mps": v1,
            "trigger_t_s": self._u(rng, k + "trigger_t_s", "trigger_t_s"),
            "maneuver_s": self._u(rng, k + "maneuver_s", "maneuver_s"),
        }

    def next(self, index: int, registry: "Registry") -> dict[str, Any]:
        """The first draw for ``index`` (attempts 0, 1, ...) whose hash is not registered.

        Each skipped draw is counted in ``registry.rejected``. Does not register the result.
        """
        for attempt in range(MAX_ATTEMPTS):
            sc = self.draw(index, attempt)
            if scenario_hash(sc) not in registry.hashes:
                return sc
            registry.rejected += 1
        raise ScenarioSpaceExhausted(f"index {index}: {MAX_ATTEMPTS} draws were all already registered")


# ---- registry and coverage -----------------------------------------------------------------------
REGISTRY_KIND = "gvd_scenario_registry"


class Registry:
    """Hashes of every accepted scenario plus the per-family, per-bucket coverage counts."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        self.hashes: set[str] = set()
        self.coverage: dict[str, dict[str, int]] = {}
        self.accepted = 0
        self.rejected = 0

    def add(self, scenario: Mapping[str, Any]) -> str:
        h = scenario_hash(scenario)
        if h in self.hashes:
            raise DuplicateScenario(h)
        self.hashes.add(h)
        fam = self.coverage.setdefault(str(scenario["family"]), {})
        key = bucket_of(scenario)
        fam[key] = fam.get(key, 0) + 1
        self.accepted += 1
        return h

    def report(self, maps: Sequence[str]) -> dict[str, dict[str, Any]]:
        total = bucket_universe(maps)
        out: dict[str, dict[str, Any]] = {}
        for fam in FAMILIES:
            buckets = self.coverage.get(fam, {})
            out[fam] = {
                "count": sum(buckets.values()),
                "covered": len(buckets),
                "total": total,
                "fraction": round(len(buckets) / total, 6) if total else 0.0,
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
            if not isinstance(doc, dict) or doc.get("kind") != REGISTRY_KIND or doc.get("schema") != SCHEMA:
                raise RegistryError(f"{p}: not a schema-{SCHEMA} scenario registry")
            reg.hashes = {str(h) for h in doc["hashes"]}
            reg.coverage = {str(f): {str(k): int(v) for k, v in b.items()} for f, b in doc["coverage"].items()}
            reg.accepted = int(doc["accepted"])
            reg.rejected = int(doc.get("rejected_duplicates", 0))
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
