"""Edge-case clip mode: one session, many 30-60 s clips, each in its own new folder.

Each clip is one run of ``scripts/collect_scene_lanes.py`` (lossless raw PNG,
all eight cameras with training-only depth/sem, the Hirochi eSBR), driven
with arguments drawn from a seeded plan:

* one random edge case from ``EDGE_CASES`` and its recipe (weather, time of
  day, spawn kind, paint filter, traffic floor),
* a random companion-traffic count up to ``max_traffic`` on every map
  (Michael, 2026-11-24 15:14 CST: "Add traffic and random spawns on every
  map"),
* a map from the pool (edge cases that need a highway or ramp spawn stay
  on ``west_coast_usa`` when it is in the pool; other maps still get a
  seeded legal spawn and planned traffic),
* a random spawn: a per-clip ``--spawn-seed`` for the deck shuffle on
  every map. The collector loads that map's road dump, places a legal
  on-road spawn (correct side of the road) and companions, and stops
  with a visible error if the map has no dump or no legal pose.

After each clip, ``quality_check`` reads the recording back (never writes
into ``raw/``) and ``write_tags`` stores ``clip_tags.json`` beside it. A bad
clip is marked ``pretrain_only`` with its reasons; nothing is deleted. A
clip folder or session folder that already exists is never reused.

The recipe asks for the edge case; it cannot force a junction or a cut-in
to happen. ``edge_case_observed`` says whether the recording shows it
(True / False), or None when this offline check cannot see it (rain, fog,
junction). A False marks the clip ``pretrain_only``.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from python.collect import long_route as _lr
from python.collect import scenario_gen as _sg
from python.collect.auto_mode import hour_to_beamng_tod
from python.collect.spawn_mix import CITY, HIGHWAY, SPEED, classify_roads, load_nav_roads, spawn_roads_path
from python.sensors.tech import TECH_GFX

EDGE_CASES: tuple[str, ...] = (
    "sharp_curve",
    "junction",
    "night",
    "rain",
    "fog",
    "faded_paint",
    "dirt_road",
    "merge",
    "cut_in",
    "heavy_traffic",
)
DECK_MAP = "west_coast_usa"
# Needs a highway or ramp spawn pool; those are not on every map.
DECK_ONLY = ("merge", "cut_in", "heavy_traffic")
# Maps with unpaved roads, from the map descriptions (UNVERIFIED per map: the
# clip's own quality check reads the semantic planes for dirt).
# spawn_mix only classifies city / highway / ramp — there is no unpaved spawn
# kind — so a dirt_road plan picks one of these maps but a legal pose can still
# be pavement (dirt share of the lower third 0.00, as on italy clip_002).
DIRT_MAPS: tuple[str, ...] = ("utah", "jungle_rock_island", "italy", "east_coast_usa", "small_island")
EGO_MODEL = "sbr"
# Requested renderer, recorded in the tags and manifest (--gfx, default Vulkan).
# The collector launches BeamNG.tech with -gfx TECH_GFX; an already-running
# BeamNG keeps the renderer it was started with.
GFX = TECH_GFX
MIN_CLIP_S = 30.0
MAX_CLIP_S = 60.0
# Long regular-driving clips (opt-in via collect_clips --long-clips).
# Short 30-60 s clips stay the edge-case batch; long clips are 10-15 min
# of ordinary driving (highway end-to-end plus a city/dirt loop when the
# map has those roads; otherwise a varied seeded route).
DEFAULT_LONG_CLIPS = 0
DEFAULT_LONG_CLIP_MIN_S = 600.0
DEFAULT_LONG_CLIP_MAX_S = 900.0
DEFAULT_LONG_HIGHWAY_FRAC = 0.7
LONG_TAG = "long"
LONG_HIGHWAY_TAG = "long_highway"
HIGHWAY_LOOP = "highway_loop"
VARIED = "varied"
ROUTES_DIR = "_routes"
ROUTE_DRIVER_FILE = "route_driver.json"
HIGHWAY_SPEED_MIN, HIGHWAY_SPEED_MAX = SPEED[HIGHWAY]
# Wide clamp so a highway-then-city/dirt loop is not stuck at highway speed.
LONG_SPEED_MIN, LONG_SPEED_MAX = 8.0, 30.0
# Skeptic ceiling scaled from ~14.3 GiB / 300 s: about 43 GiB per 900 s clip.
# The 20 GiB free-space floor and 3.5 GiB per-file stop are not loosened.
LONG_CLIP_DISK_GIB_PER_900S = 43.0
SPAWN_KIND = {"merge": "ramp", "cut_in": "highway", "heavy_traffic": "highway", "sharp_curve": "city", "junction": "city"}
CUT_IN_AHEAD_M = 25.0
# Quality thresholds (quick check, not a training filter).
STOP_FILE_REASON = "stop_file"  # session.json stop_reason when the pause/stop file is present
MIN_MAIN_HZ = 5.0            # half the 10 Hz plan
MIN_MOVING_MPS = 2.0         # median ego speed
CLIP_CLASSES = ("train", "pretrain_only", "reject")
SHARP_CURVE_PER_M = 1.0 / 50.0   # |yaw_rate| / speed: a 50 m radius or tighter
SHARP_CURVE_MIN_MPS = 5.0
NIGHT_MAX_LUMA = 60.0        # mean main-camera luma on sampled frames
FADED_MAX_PAINT_SHARE = 0.7  # rows with any painted lane label
DIRT_MIN_SHARE = 0.2         # lower third of main_sem
DIRT_CLASSES = ("MUD", "SAND", "ROCK", "GRAVEL", "DIRT")
CUT_IN_FROM_M = 2.5          # lateral offset before
CUT_IN_TO_M = 1.0            # lateral offset after, ahead within CUT_IN_AHEAD_MAX_M
CUT_IN_AHEAD_MAX_M = 30.0
CUT_IN_WINDOW_S = 6.0        # the "out" sighting must be this recent when the car is in lane
CUT_IN_BEND_MAX_M = 0.75     # road bend at the car's range (k * ahead^2 / 2) above this: row not read
HEAVY_PLACED_SHARE = 0.75


@dataclass
class ClipPlan:
    index: int
    seed: int
    edge_case: str
    map: str
    traffic: int
    weather: str
    time_of_day_h: float
    duration_s: float
    spawn_seed: int
    spawn_kind: str | None
    min_paint_cov: float | None
    traffic_ahead_m: float | None
    ego_model: str = EGO_MODEL
    notes: list[str] = field(default_factory=list)
    long_highway: bool = False
    long: bool = False
    long_route: str | None = None
    long_direction: int | None = None
    route_legs: list[str] = field(default_factory=list)
    route_summary: dict[str, Any] | None = None
    speed_min: float | None = None
    speed_max: float | None = None
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clip_rng(seed: int, index: int) -> random.Random:
    return random.Random(f"gvd-clip:{int(seed)}:{int(index)}")


def long_clip_indices(clips: int, long_clips: int, seed: int) -> tuple[int, ...]:
    """Spread ``long_clips`` indices through ``[0, clips)`` using ``seed``.

    Deterministic. One index is drawn in each equal-sized bucket so the
    long clips are mixed through the batch, not packed at the end.
    """
    clips = int(clips)
    n = int(long_clips)
    if n < 0:
        raise ValueError(f"long_clips must be 0 or more, not {n}")
    if n == 0 or clips <= 0:
        return ()
    if n > clips:
        raise ValueError(f"long_clips {n} exceeds clips {clips}")
    rng = random.Random(f"gvd-long-clips:{int(seed)}:{clips}:{n}")
    picked = []
    for i in range(n):
        lo = i * clips // n
        hi = (i + 1) * clips // n
        picked.append(rng.randrange(lo, hi))
    return tuple(picked)


@lru_cache(maxsize=32)
def map_has_highway_pool(map_name: str) -> bool:
    """True when the map's road dump has at least one highway-classified road.

    Uses ``spawn_roads_path`` (a live dump under roads_dir() wins, otherwise
    the bundled fixture). A missing or unreadable dump is not a highway map.
    """
    try:
        path = spawn_roads_path(str(map_name))
        if path is None or not path.is_file():
            return False
        pools = classify_roads(load_nav_roads(path))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return bool(pools.get(HIGHWAY))


def highway_maps(maps: Iterable[str]) -> tuple[str, ...]:
    """Session maps that have a highway spawn pool, in pool order."""
    return tuple(m for m in maps if str(m) and map_has_highway_pool(str(m)))


@lru_cache(maxsize=32)
def map_has_city_pool(map_name: str) -> bool:
    """True when the map's road dump has at least one city-classified road."""
    try:
        path = spawn_roads_path(str(map_name))
        if path is None or not path.is_file():
            return False
        pools = classify_roads(load_nav_roads(path))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return bool(pools.get(CITY))


def city_maps(maps: Iterable[str]) -> tuple[str, ...]:
    return tuple(m for m in maps if str(m) and map_has_city_pool(str(m)))


@lru_cache(maxsize=32)
def map_has_dirt_roads(map_name: str) -> bool:
    """True when the map's road dump has unpaved roads (dirt, mud, gravel, tire tracks) by road material.

    From the dump, not from a list of map names (``DIRT_MAPS`` is only for the
    ``dirt_road`` edge case). A missing or unreadable dump has no dirt.
    """
    try:
        return _lr.map_unpaved_m(str(map_name)) > 0.0
    except (OSError, ValueError, KeyError, TypeError):
        return False


@lru_cache(maxsize=64)
def _route_cached(map_name: str, seed: int, direction: int, duration_s: float) -> "_lr.Route | None":
    try:
        return _lr.route_for_map(map_name, seed=int(seed), direction=int(direction), duration_s=float(duration_s))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def plan_route(plan: ClipPlan) -> "_lr.Route | None":
    """The real route of a highway-loop clip (planned from the road dump; same plan, same route)."""
    if plan.long_route != HIGHWAY_LOOP or plan.long_direction is None:
        return None
    wanted = (plan.route_summary or {}).get("requested_direction", plan.long_direction)
    return _route_cached(plan.map, int(plan.spawn_seed), int(wanted), float(plan.duration_s))


def _route_summary(route: "_lr.Route") -> dict[str, Any]:
    return {
        "highway_m": round(route.highway_m, 1),
        "return_m": round(route.return_m, 1),
        "dirt_m": round(route.dirt_m, 1),
        "city_m": round(route.city_m, 1),
        "total_m": round(route.total_m, 1),
        "direction": int(route.direction),
        "requested_direction": int(route.requested_direction),
        "bearing_deg": round(route.bearing_deg(), 1),
        "start_road": route.start_road,
        "far_road": route.far_road,
    }


def apply_long_highway(
    plan: ClipPlan,
    *,
    min_s: float,
    max_s: float,
    maps: Iterable[str] | None = None,
    highway_frac: float = DEFAULT_LONG_HIGHWAY_FRAC,
    ordinal: int | None = None,
) -> ClipPlan:
    """Turn one planned clip into a long regular-driving run.

    With probability ``highway_frac``, when the session pool has a highway
    map, the clip is a highway-first route: spawn at one end of a highway
    (direction alternates by clip index), drive to the far end, then loop
    back via city and dirt roads when that map has them.

    Maps with no highway or no dirt are not skipped. They still get a long
    clip on a varied seeded route, and are not tagged ``long_highway``.
    """
    if float(min_s) <= 0.0 or float(max_s) < float(min_s):
        raise ValueError(f"long clip length range {min_s}-{max_s} s is empty")
    frac = float(highway_frac)
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"long_highway_frac must be in [0, 1], not {highway_frac}")
    pool = tuple(str(m) for m in (maps if maps is not None else (plan.map,)) if str(m))
    if not pool:
        raise ValueError("a long clip needs at least one map")
    rng = random.Random(f"gvd-long-clip:{int(plan.seed)}:{int(plan.index)}")
    duration = round(rng.uniform(float(min_s), float(max_s)), 3)
    hwy = highway_maps(pool)
    highway_first = bool(hwy) and (rng.random() < frac)
    # The requested direction alternates with the long clip's place in the batch (not its clip index).
    direction = (int(plan.index) if ordinal is None else int(ordinal)) % 2
    spawn_seed = rng.randrange(1, 2**31 - 1)
    notes = list(plan.notes)
    route = None
    map_name = plan.map
    if highway_first:
        map_name = plan.map if plan.map in hwy else rng.choice(hwy)
        route = _route_cached(map_name, int(spawn_seed), direction, float(duration))
        if route is None:
            notes.append(f"no highway end-to-end route could be planned on {map_name}; varied span roaming instead")
    if route is not None:
        route_kind = HIGHWAY_LOOP
        spawn_kind: str | None = HIGHWAY
        tagged_highway = True
        direction = int(route.direction)
        legs = list(route.legs)
        summary: dict[str, Any] | None = _route_summary(route)
    else:
        map_name = rng.choice(pool)
        route_kind = VARIED
        if map_has_city_pool(map_name):
            spawn_kind = CITY
        elif map_has_highway_pool(map_name):
            spawn_kind = HIGHWAY
        else:
            spawn_kind = None
        tagged_highway = False
        direction = None
        legs = [VARIED]
        summary = None
    tags = list(plan.tags)
    if LONG_TAG not in tags:
        tags.append(LONG_TAG)
    if LONG_TAG not in notes:
        notes.append(LONG_TAG)
    if tagged_highway:
        if LONG_HIGHWAY_TAG not in tags:
            tags.append(LONG_HIGHWAY_TAG)
        if LONG_HIGHWAY_TAG not in notes:
            notes.append(LONG_HIGHWAY_TAG)
    return replace(
        plan,
        map=map_name,
        duration_s=duration,
        spawn_kind=spawn_kind,
        spawn_seed=int(spawn_seed),
        long=True,
        long_highway=tagged_highway,
        long_route=route_kind,
        long_direction=direction,
        route_legs=list(legs),
        route_summary=summary,
        speed_min=LONG_SPEED_MIN,
        speed_max=LONG_SPEED_MAX,
        min_paint_cov=None,
        tags=tags,
        notes=notes,
    )


def plan_clip(
    index: int,
    seed: int,
    maps: Iterable[str],
    max_traffic: int,
    *,
    min_s: float = MIN_CLIP_S,
    max_s: float = MAX_CLIP_S,
    edge_cases: Iterable[str] | None = None,
) -> ClipPlan:
    """The plan for clip ``index`` of a session seeded ``seed``. Same inputs, same plan."""
    pool = tuple(str(m) for m in maps if str(m))
    if not pool:
        raise ValueError("clip mode needs at least one map")
    cases = tuple(edge_cases or EDGE_CASES)
    bad = [c for c in cases if c not in EDGE_CASES]
    if bad:
        raise ValueError(f"unknown edge case(s) {bad}; choose from {EDGE_CASES}")
    if float(min_s) <= 0.0 or float(max_s) < float(min_s):
        raise ValueError(f"clip length range {min_s}-{max_s} s is empty")
    max_traffic = max(0, int(max_traffic))
    rng = clip_rng(seed, index)
    case = rng.choice(cases)
    notes: list[str] = []
    if case in DECK_ONLY:
        if DECK_MAP in pool:
            map_name = DECK_MAP
        else:
            map_name = rng.choice(pool)
            notes.append(f"{case} wants {DECK_MAP} (spawn deck/companions); not in the map pool")
    elif case == "dirt_road":
        # Map pool only. Do not set spawn_kind: the deck has no dirt/unpaved kind.
        dirt = [m for m in pool if m in DIRT_MAPS]
        map_name = rng.choice(dirt or list(pool))
        if not dirt:
            notes.append("no dirt map in the pool")
    else:
        map_name = rng.choice(pool)
    if case == "heavy_traffic":
        traffic = max_traffic
    elif case == "cut_in":
        traffic = rng.randint(min(2, max_traffic), max_traffic) if max_traffic else 0
    else:
        traffic = rng.randint(0, max_traffic)
    if case == "night":
        tod = (21.0 + rng.uniform(0.0, 7.5)) % 24.0
    else:
        tod = rng.uniform(8.0, 17.0)
    weather = {"rain": "rain", "fog": "fog"}.get(case, "clear")
    duration = round(rng.uniform(float(min_s), float(max_s)), 3)
    spawn_seed = rng.randrange(1, 2**31 - 1)
    return ClipPlan(
        index=int(index),
        seed=int(seed),
        edge_case=case,
        map=map_name,
        traffic=int(traffic),
        weather=weather,
        time_of_day_h=round(tod, 3),
        duration_s=duration,
        spawn_seed=int(spawn_seed),
        spawn_kind=(
            None
            if case in DECK_ONLY and map_name != DECK_MAP
            else SPAWN_KIND.get(case)
        ),
        min_paint_cov=0.0 if case in ("faded_paint", "dirt_road") else None,
        traffic_ahead_m=CUT_IN_AHEAD_M if case == "cut_in" else None,
        notes=notes,
    )


SCENARIO_TAG = "scenario_gen"
SCENARIO_FILE = "scenario.json"
SCENARIO_REGISTRY_FILE = "scenario_registry.json"
SCENARIO_COVERAGE_FILE = "scenario_coverage.json"


def scenario_clip_plan(scenario: Mapping[str, Any], index: int, seed: int) -> ClipPlan:
    """The ``ClipPlan`` for a generated scenario (opt-in ``--scenario-gen``; ``plan_clip`` is not used).

    Only what ``collect_scene_lanes.py`` already has flags for reaches it: map, spawn seed and kind, traffic count,
    weather, time of day, clip length, the ego speed clamp, and (cut-in) ``--traffic-ahead-m``. The actor
    maneuvers and the ego route kind stay in ``scenario.json``; nothing executes them yet (unproven live).
    ``edge_case`` is the family name, so a cut-in clip is read by the same cut-in observer as the edge case.
    """
    fam = str(scenario["family"])
    lo, hi = _sg.ego_speed(scenario)
    h = _sg.scenario_hash(scenario)
    return ClipPlan(
        index=int(index),
        seed=int(seed),
        edge_case=fam,
        map=str(scenario["map"]),
        traffic=int(scenario["traffic"]),
        weather=str(scenario["weather"]),
        time_of_day_h=float(scenario["tod_h"]),
        duration_s=float(scenario["duration_s"]),
        spawn_seed=int(scenario["spawn_seed"]),
        spawn_kind=scenario["spawn_kind"],
        min_paint_cov=None,
        traffic_ahead_m=float(scenario["actors"][0]["s0_m"]) if fam == "cut_in" else None,
        notes=[f"scenario {h}"],
        speed_min=float(lo),
        speed_max=float(hi),
        tags=[SCENARIO_TAG, fam],
    )


def write_scenario(clip: Path | str, scenario: Mapping[str, Any], *, seed: int, index: int) -> Path:
    """``scenario.json`` beside the recording (created once; an existing file is never replaced)."""
    path = Path(clip) / SCENARIO_FILE
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(_sg.scenario_doc(scenario, seed=seed, index=index), indent=2) + "\n")
    return path


def write_scenario_coverage(
    session: Path | str, registry: "_sg.Registry", maps: Iterable[str], max_traffic: int = _sg.TRAFFIC_MAX
) -> Path:
    """``scenario_coverage.json`` in the session folder: the cumulative coverage table at this moment."""
    path = Path(session) / SCENARIO_COVERAGE_FILE
    tmp = path.with_suffix(".json.tmp")
    payload = {
        "kind": "gvd_scenario_coverage",
        "schema": _sg.SCHEMA,
        "accepted": registry.accepted,
        "rejected_duplicates": registry.rejected,
        "coverage": {f: dict(sorted(b.items())) for f, b in sorted(registry.coverage.items())},
        "report": registry.report(tuple(maps), max_traffic),
    }
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def clip_argv(
    plan: ClipPlan,
    out_dir: Path,
    *,
    chase: bool = False,
    extra: Iterable[str] = (),
    route_plan: Path | str | None = None,
) -> list[str]:
    """``collect_scene_lanes.py`` arguments for one clip (lossless raw writer, one map, the eSBR).

    A highway-loop clip needs ``route_plan`` (the planned route's JSON): the
    collector spawns at its start and drives it. Without one, such a clip
    would roam freely, so that is an error rather than a silent fallback.
    """
    argv = [
        # --clip-s is the planned length; --minutes is not passed (it has a 60 s
        # floor and would be overridden anyway once --clip-s is set).
        "--clip-s", repr(float(plan.duration_s)),
        # A one-map rotation, not --map: only a segment load runs the seeded deck
        # spawn and queues companion traffic (--map kept the loaded pose, 0 cars).
        "--maps", plan.map,
        # Full-rate depth/sem: at a steady 4-5 Hz the gate would thin the whole clip.
        "--gt-thin", "off",
        "--out", str(out_dir),
        "--ego-model", plan.ego_model,
        "--traffic", str(int(plan.traffic)),
        "--weather", plan.weather,
        # BeamNG's own 0-1 time (0 noon, 0.5 midnight): an hour such as 00:30
        # would otherwise be read as a 0-1 value by environment_commands.
        "--time-of-day", f"{hour_to_beamng_tod(plan.time_of_day_h):.4f}",
        "--no-vary-env",
        "--smoke-s", "0",
        "--spawn-seed", str(int(plan.spawn_seed)),
        "--excursion-seed", str(int(plan.spawn_seed) % 100000),
    ]
    if plan.spawn_kind:
        argv += ["--spawn-kind", plan.spawn_kind]
    if plan.min_paint_cov is not None:
        argv += ["--min-paint-cov", f"{plan.min_paint_cov:g}"]
    if plan.traffic_ahead_m is not None:
        argv += ["--traffic-ahead-m", f"{plan.traffic_ahead_m:g}"]
    if plan.speed_min is not None:
        argv += ["--speed-min", repr(float(plan.speed_min))]
    if plan.speed_max is not None:
        argv += ["--speed-max", repr(float(plan.speed_max))]
    if plan.long:
        # Default collector --segment-min is 12 min; a 15 min clip must not be split.
        minutes = max(1, int(math.ceil(float(plan.duration_s) / 60.0)))
        argv += ["--segment-min", repr(float(minutes))]
        if plan.long_route == HIGHWAY_LOOP:
            if route_plan is None:
                raise ValueError(f"clip {plan.index} is a highway loop; clip_argv needs its route_plan file")
            # The route driver owns the AI for this clip: no random excursions, no free span roaming.
            argv += ["--route-plan", str(route_plan), "--no-excursions"]
        else:
            argv += ["--route", "span"]
    if chase:
        argv.append("--chase-cam")
    argv += [str(x) for x in extra]
    return argv


def _create_new(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=False)
        return True
    except FileExistsError:
        return False


def new_session_dir(root: Path | str, stamp: str | None = None) -> Path:
    """``<root>/clips_<stamp>`` (``_2``, ``_3``... when taken). Always a new folder."""
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    base = Path(root) / f"clips_{stamp}"
    n = 1
    while True:
        cand = base if n == 1 else base.with_name(f"{base.name}_{n}")
        if _create_new(cand):
            return cand
        n += 1


def new_clip_dir(session: Path | str, plan: ClipPlan) -> Path:
    """``clip_<NNN>_<edge>_<map>`` (``_r1``, ``_r2``... when taken). Always a new, empty folder.

    A long regular-driving clip has no edge case it is recorded for (its plan still carries one, which the
    short clips use), so its folder says ``long`` where the edge case would be.
    """
    base = f"clip_{int(plan.index):03d}_{'long' if plan.long else plan.edge_case}_{plan.map}"
    for n in range(0, 10000):
        cand = Path(session) / (base if n == 0 else f"{base}_r{n}")
        if _create_new(cand):
            return cand
    raise RuntimeError(f"no free clip folder for {base}")


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _sample_files(folder: Path, n: int = 5) -> list[Path]:
    files = sorted(folder.rglob("*.png"))
    if len(files) <= n:
        return files
    step = (len(files) - 1) / float(n - 1)
    return [files[int(round(i * step))] for i in range(n)]


def _observe(plan: ClipPlan, clip: Path, rows: list[dict[str, Any]], gt: list[dict[str, Any]], placed: int) -> tuple[bool | None, str]:
    import cv2
    import numpy as np

    case = plan.edge_case
    if case in ("rain", "fog"):
        return None, f"{case}: weather command sent; not observable from the recording offline"
    if case == "junction":
        return None, "junction: requested via a city spawn; not observable from state.jsonl offline"
    if case == "sharp_curve":
        best = 0.0
        for row in rows:
            ego = row.get("ego") or {}
            yr, sp = _num(ego.get("yaw_rate")), _num(ego.get("speed_mps"))
            if yr is None or sp is None or sp < SHARP_CURVE_MIN_MPS:
                continue
            best = max(best, abs(yr) / sp)
        radius = math.inf if best <= 0 else 1.0 / best
        return best >= SHARP_CURVE_PER_M, f"sharp_curve: tightest radius {radius:.0f} m (need <= {1.0 / SHARP_CURVE_PER_M:.0f} m)"
    if case == "merge":
        kinds = {str(r.get("spawn_type")) for r in rows if r.get("spawn_type")}
        return "ramp" in kinds, f"merge: spawn types {sorted(kinds)}"
    if case == "heavy_traffic":
        need = max(1, math.ceil(HEAVY_PLACED_SHARE * max(1, plan.traffic)))
        return placed >= need, f"heavy_traffic: {placed} companions placed, need {need} of {plan.traffic}"
    if case == "night":
        lumas = []
        for f in _sample_files(clip / "raw" / "main"):
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                lumas.append(float(img.mean()))
        if not lumas:
            return False, "night: no main frame to measure"
        mean = sum(lumas) / len(lumas)
        return mean <= NIGHT_MAX_LUMA, f"night: mean main luma {mean:.0f} (need <= {NIGHT_MAX_LUMA:.0f})"
    if case == "faded_paint":
        vals = []
        for row in gt:
            valid = (row.get("tech") or {}).get("lane_gt_valid")
            if isinstance(valid, list) and valid:
                vals.append(any((_num(v) or 0.0) > 0.5 for v in valid[:-1]))
        if not vals:
            return False, "faded_paint: no lane labels"
        share = sum(vals) / len(vals)
        return share <= FADED_MAX_PAINT_SHARE, f"faded_paint: painted-label share {share:.2f} (need <= {FADED_MAX_PAINT_SHARE})"
    if case == "dirt_road":
        try:
            classes = json.loads((clip / "sem_classes.json").read_text(encoding="utf-8")).get("classes") or {}
        except Exception:
            return False, "dirt_road: no sem_classes.json"
        ids = [int(k) for k, v in classes.items() if str(v).upper() in DIRT_CLASSES]
        best = 0.0
        for f in _sample_files(clip / "raw" / "main_sem"):
            sem = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if sem is None or not ids:
                continue
            low = sem[int(sem.shape[0] * 2 / 3):, :]
            best = max(best, float(np.isin(low, ids).mean()))
        return best >= DIRT_MIN_SHARE, f"dirt_road: dirt share of the lower third {best:.2f} (need >= {DIRT_MIN_SHARE})"
    if case == "cut_in":
        # A car seen >= CUT_IN_FROM_M out, then within CUT_IN_TO_M of the ego
        # line, both ahead, within CUT_IN_WINDOW_S. A plain lead car is never
        # "out". Rows where the road bends enough to fake that offset at the
        # car's range (a lead car on a curve) are not read, and an old "out"
        # sighting expires, so tailing a car long after it merged is not one.
        seen: dict[str, float | None] = {}
        for row in rows:
            ego = row.get("ego") or {}
            pos, d = ego.get("pos"), ego.get("dir")
            if not (isinstance(pos, list) and isinstance(d, list) and len(pos) >= 2 and len(d) >= 2):
                continue
            norm = math.hypot(d[0], d[1]) or 1.0
            fx, fy = d[0] / norm, d[1] / norm
            t = _num(row.get("t"))
            yr, sp = _num(ego.get("yaw_rate")), _num(ego.get("speed_mps"))
            bend_k = abs(yr) / sp if yr is not None and sp is not None and sp > 0.5 else 0.0
            for name, t_out in list(seen.items()):
                if t is not None and t_out is not None and t - t_out > CUT_IN_WINDOW_S:
                    del seen[name]
            for car in row.get("traffic") or []:
                cp = car.get("pos") if isinstance(car, dict) else None
                if not (isinstance(cp, list) and len(cp) >= 2):
                    continue
                dx, dy = cp[0] - pos[0], cp[1] - pos[1]
                ahead = dx * fx + dy * fy
                lat = abs(-dx * fy + dy * fx)
                name = str(car.get("name"))
                if 0.5 * bend_k * ahead * ahead > CUT_IN_BEND_MAX_M:
                    continue
                if 0.0 < ahead < CUT_IN_AHEAD_MAX_M:
                    if lat >= CUT_IN_FROM_M:
                        seen[name] = t
                    elif lat <= CUT_IN_TO_M and name in seen:
                        return True, f"cut_in: {name} moved into the ego lane {ahead:.0f} m ahead"
        return False, "cut_in: no car crossed into the ego lane ahead"
    return None, f"{case}: no offline observation rule"


def quality_check(clip: Path | str, plan: ClipPlan, *, exit_code: int) -> dict[str, Any]:
    """Quick read-only check of one clip. Bad clips are marked ``pretrain_only``, never deleted."""
    import cv2

    from python.sensors.cameras import CAM_IDS

    clip = Path(clip)
    reasons: list[str] = []
    if int(exit_code) != 0:
        reasons.append(f"collector exit {int(exit_code)}")
    rows = _rows(clip / "state.jsonl")
    gt = _rows(clip / "gt.jsonl")
    raw = clip / "raw"
    lossy = [str(p.relative_to(clip)) for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")] if raw.is_dir() else []
    if lossy:
        reasons.append(f"lossy frame files present ({len(lossy)})")
    ts = [t for t in (_num(r.get("t")) for r in rows) if t is not None]
    span = (max(ts) - min(ts)) if len(ts) >= 2 else 0.0
    mains = sum(1 for r in rows if "main" in (r.get("cams") or {}))
    hz = mains / span if span > 0 else 0.0
    if hz < MIN_MAIN_HZ:
        reasons.append(f"main camera {hz:.1f} Hz over {span:.1f} s (need >= {MIN_MAIN_HZ:.0f})")
    if span < 0.5 * float(plan.duration_s):
        reasons.append(f"recorded {span:.1f} s of a {plan.duration_s:.0f} s clip")
    missing = []
    for cid in CAM_IDS:
        for sub in (cid, f"{cid}_depth", f"{cid}_sem"):
            if not any((raw / sub).rglob("*.png")):
                missing.append(sub)
    if missing:
        reasons.append(f"no frames for {','.join(missing)}")
    undecodable = []
    for cid in CAM_IDS:
        for sub in (cid, f"{cid}_depth", f"{cid}_sem"):
            files = sorted((raw / sub).rglob("*.png"))
            for f in files[:1] + files[-1:]:
                if cv2.imread(str(f), cv2.IMREAD_UNCHANGED) is None:
                    undecodable.append(str(f.relative_to(clip)))
    if undecodable:
        reasons.append(f"undecodable frames {undecodable[:3]}")
    speeds = sorted(s for s in (_num((r.get("ego") or {}).get("speed_mps")) for r in rows) if s is not None)
    median = speeds[len(speeds) // 2] if speeds else 0.0
    if median < MIN_MOVING_MPS:
        reasons.append(f"ego median speed {median:.1f} m/s (need >= {MIN_MOVING_MPS:.0f})")
    if any((_num((r.get("ego") or {}).get("damage")) or 0.0) > 0.0 for r in rows) or any(r.get("impact") for r in rows):
        reasons.append("ego damaged or impact logged")
    placed = 0
    for r in rows:
        names = {str(c.get("name")) for c in (r.get("traffic") or []) if isinstance(c, dict)}
        placed = max(placed, sum(1 for n in names if n.startswith("gvd_traffic_")))
    observed, note = _observe(plan, clip, rows, gt, placed)
    if plan.long:
        observed, note = None, f"{LONG_TAG}: edge-case observation skipped; long regular-driving run"
    elif observed is False:
        reasons.append(f"edge case not observed ({note})")
    clip_class = "train" if not reasons else ("reject" if (len(rows) == 0 or lossy or undecodable) else "pretrain_only")
    return {
        "quality": "pretrain_only" if reasons else "train",
        "clip_class": clip_class,
        "reasons": reasons,
        "rows": len(rows),
        "span_s": round(span, 3),
        "main_hz": round(hz, 3),
        "median_speed_mps": round(median, 3),
        "traffic_placed": int(placed),
        "edge_case_observed": observed,
        "edge_case_note": note,
    }


def write_tags(
    clip: Path | str, plan: ClipPlan, qc: Mapping[str, Any], extra: Mapping[str, Any] | None = None, *, gfx: str = GFX
) -> Path:
    """``clip_tags.json`` beside the recording (created once; an existing file is never replaced)."""
    path = Path(clip) / "clip_tags.json"
    payload = {
        "kind": "gvd_clip_tags",
        "edge_case": plan.edge_case,
        "map": plan.map,
        "traffic_requested": plan.traffic,
        "traffic_placed": qc.get("traffic_placed"),
        "weather": plan.weather,
        "time_of_day_h": plan.time_of_day_h,
        "duration_s": plan.duration_s,
        "seed": plan.seed,
        "index": plan.index,
        "spawn_seed": plan.spawn_seed,
        "spawn_kind": plan.spawn_kind,
        "ego_model": plan.ego_model,
        "gfx": gfx,
        "lossless": True,
        "quality": qc.get("quality"),
        "reasons": list(qc.get("reasons") or []),
        "edge_case_observed": qc.get("edge_case_observed"),
        "edge_case_note": qc.get("edge_case_note"),
        "qc": dict(qc),
        "plan_notes": list(plan.notes),
        "tags": list(plan.tags),
        "long": bool(plan.long),
        # Plan-level (what was asked for before the collector ran); the measured outcome is ``route_verdict`` and
        # ``route_measure`` in the same file, scored from the recorded GT pose.
        "long_highway_planned": bool(plan.long_highway),
        "long_route_planned": plan.long_route,
        "long_direction_planned": plan.long_direction,
        "route_legs_planned": list(plan.route_legs),
        "route_summary_planned": plan.route_summary,
        **dict(extra or {}),
    }
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
    return path


def write_route_plan(session: Path | str, clip: Path | str, route: "_lr.Route") -> Path:
    """The planned route as ``<session>/_routes/<clip>.json`` (outside the clip folder; never replaced)."""
    folder = Path(session) / ROUTES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{Path(clip).name}.json"
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(route.to_json()) + "\n")
    return path


def ego_samples(clip: Path | str) -> list[tuple[float, float]]:
    """Ground-truth ego x, y from ``state.jsonl``, in recording order (rows without a position are skipped)."""
    out: list[tuple[float, float]] = []
    for row in _rows(Path(clip) / "state.jsonl"):
        pos = (row.get("ego") or {}).get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            x, y = _num(pos[0]), _num(pos[1])
            if x is not None and y is not None:
                out.append((x, y))
    return out


def measure_clip(clip: Path | str, route: "_lr.Route") -> dict[str, Any]:
    """How far the route was actually driven, from the recorded GT pose (not from what the driver sent)."""
    return _lr.measure_route(route, ego_samples(clip))


MIN_DRIVEN_M = 100.0
VERDICT_DELIVERED = ("completed", "drive_around")


def route_verdict(plan: ClipPlan, code: int, qc: Mapping[str, Any], measure: Mapping[str, Any] | None) -> str:
    """What a long clip actually did, from the collector's exit code, the quality check and the GT route measure.

    completed: route clip, far end reached and loop closed (GT pose). drive_around: a varied clip with no route
    that ran and was not rejected. far_end_only / partial / not_driven: a route clip that fell short.
    failed / rejected: the collector failed, or the recording is unusable.
    """
    if int(code) != 0:
        return "failed"
    if qc.get("clip_class") == "reject":
        return "rejected"
    if measure is None:
        return "drive_around"
    if measure.get("far_end_reached") and measure.get("loop_closed"):
        return "completed"
    if measure.get("far_end_reached"):
        return "far_end_only"
    return "partial" if float(measure.get("driven_m") or 0.0) >= MIN_DRIVEN_M else "not_driven"


def route_totals(measures: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The session-level roll-up of per-clip route measures."""
    ms = [m for m in measures if m]
    n = len(ms)
    return {
        "route_clips": n,
        "far_end_reached": sum(1 for m in ms if m.get("far_end_reached")),
        "loop_closed": sum(1 for m in ms if m.get("loop_closed")),
        "mean_highway_fraction": round(sum(float(m.get("highway_fraction") or 0.0) for m in ms) / n, 4) if n else None,
        "driven_m": round(sum(float(m.get("driven_m") or 0.0) for m in ms), 1),
        "dirt_driven_m": round(sum(float(m.get("dirt_driven_m") or 0.0) for m in ms), 1),
    }


def run_clips(
    root: Path | str,
    *,
    clips: int,
    seed: int,
    maps: Iterable[str],
    max_traffic: int,
    runner: Callable[[list[str]], int],
    min_s: float = MIN_CLIP_S,
    max_s: float = MAX_CLIP_S,
    edge_cases: Iterable[str] | None = None,
    chase: bool = False,
    extra: Iterable[str] = (),
    log: Callable[[str], None] = print,
    gfx: str = GFX,
    after_clip: Callable[..., str | None] | None = None,
    stop_file: Path | str | None = None,
    long_clips: int = DEFAULT_LONG_CLIPS,
    long_min_s: float = DEFAULT_LONG_CLIP_MIN_S,
    long_max_s: float = DEFAULT_LONG_CLIP_MAX_S,
    long_highway_frac: float = DEFAULT_LONG_HIGHWAY_FRAC,
    session_id: str | None = None,
    scenario_gen: "_sg.ScenarioGenerator | None" = None,
    scenario_registry: "_sg.Registry | None" = None,
) -> Path:
    """Record ``clips`` clips into a new session folder. ``runner(argv)`` runs the collector.

    ``after_clip(clip, plan, code, qc)`` may return a ``stop_reason`` to halt
    the batch; that reason is written to ``session.json`` and remaining clips
    are not started.

    ``stop_file``: checked before each clip. When it exists the batch ends with
    ``stop_reason=stop_file``; a clip already recording finishes and is tagged
    first. The file is never deleted here (remove it to resume).

    ``scenario_gen`` (opt-in, default off): plan every clip from the scenario generator instead of ``plan_clip``.
    Each clip gets ``scenario.json``; the dedupe registry (``<root>/scenario_registry.json``, or
    ``scenario_registry``) is updated and saved after every clip, and ``scenario_coverage.json`` is written to the
    session. Not combined with long clips. With ``scenario_gen=None`` nothing here changes.
    """
    maps = tuple(maps)
    if scenario_gen is not None:
        if int(long_clips) > 0:
            raise ValueError("scenario_gen cannot be combined with long clips")
        if scenario_registry is None:
            scenario_registry = _sg.Registry.load(Path(root) / SCENARIO_REGISTRY_FILE)
        if scenario_registry.path is None:
            scenario_registry.path = Path(root) / SCENARIO_REGISTRY_FILE
    cases = tuple(edge_cases or EDGE_CASES)
    session = new_session_dir(root, session_id)
    results: list[dict[str, Any]] = []
    stop_reason: str | None = None
    manifest = session / "session.json"

    def _save() -> None:
        tmp = manifest.with_suffix(".json.tmp")
        payload: dict[str, Any] = {
            "kind": "gvd_clip_session",
            "clips": int(clips),
            "seed": int(seed),
            "maps": list(maps),
            "max_traffic": int(max_traffic),
            "edge_cases": list(cases),
            "min_s": float(min_s),
            "max_s": float(max_s),
            "chase_cam": bool(chase),
            "ego_model": EGO_MODEL,
            "gfx": gfx,
            "session_id": session.name[len("clips_"):],
            "long_clips": int(long_clips),
            "long_min_s": float(long_min_s),
            "long_max_s": float(long_max_s),
            "long_highway_frac": float(long_highway_frac),
            # Planned = counted when the clip was planned, before its collector ran.
            "long_clips_planned": int(sum(long_planned.values())),
            "long_clips_planned_by_route": dict(long_planned),
            # Delivered = counted after the run: collector exit 0, not rejected, and (route clips) the GT pose
            # reached the far end and closed the loop. long_clip_verdicts says what the others did.
            "long_clips_delivered": int(sum(long_delivered.values())),
            "long_clips_delivered_by_route": dict(long_delivered),
            "long_clip_verdicts": dict(verdicts),
            "long_route_totals": route_totals(route_measures),
            "results": results,
        }
        if scenario_gen is not None:
            payload["scenario_gen"] = {
                "seed": scenario_gen.seed,
                "families": list(scenario_gen.families),
                "skipped_families": list(scenario_gen.skipped_families),
                "max_traffic": scenario_gen.max_traffic,
                "registry": str(scenario_registry.path),
            }
        if stop_reason:
            payload["stop_reason"] = stop_reason
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(manifest)

    long_planned = {HIGHWAY_LOOP: 0, VARIED: 0}
    long_delivered = {HIGHWAY_LOOP: 0, VARIED: 0}
    verdicts: dict[str, int] = {}
    route_measures: list[dict[str, Any]] = []
    _save()
    long_at = set(long_clip_indices(int(clips), int(long_clips), int(seed)))
    long_order = sorted(long_at)
    if int(long_clips) > 0 and not highway_maps(maps):
        log(
            "long clips: no highway map in the pool; falling back to varied "
            "drive-around routes (maps are not skipped)"
        )
    for index in range(int(clips)):
        if stop_file is not None and Path(stop_file).exists():
            stop_reason = STOP_FILE_REASON
            log(f"session stop reason={stop_reason} ({stop_file}); {index} clip(s) recorded")
            _save()
            break
        if scenario_gen is not None:
            scenario = scenario_gen.next(index, scenario_registry)
            problems = _sg.validate(scenario, maps=scenario_gen.maps, max_traffic=scenario_gen.max_traffic, geometry=True)
            if problems:  # validate before planning: an invalid scenario never reaches the registry, a clip folder or the collector
                raise ValueError(f"scenario for clip {index} is invalid: {problems}")
            scenario_registry.add(scenario)
            scenario_registry.save()
            plan = scenario_clip_plan(scenario, index, scenario_gen.seed)
        else:
            scenario = None
            plan = plan_clip(index, seed, maps, max_traffic, min_s=min_s, max_s=max_s, edge_cases=cases)
        if index in long_at:
            plan = apply_long_highway(
                plan, min_s=long_min_s, max_s=long_max_s, maps=maps,
                highway_frac=long_highway_frac, ordinal=long_order.index(index),
            )
            # apply_long_highway always returns a long plan (it raises on an empty pool): planned, not yet delivered.
            long_planned[plan.long_route] += 1
        clip = new_clip_dir(session, plan)
        if scenario is not None:
            write_scenario(clip, scenario, seed=scenario_gen.seed, index=index)
            write_scenario_coverage(session, scenario_registry, scenario_gen.maps, scenario_gen.max_traffic)
        route = plan_route(plan)
        route_file = write_route_plan(session, clip, route) if route is not None else None
        argv = clip_argv(plan, clip, chase=chase, extra=extra, route_plan=route_file)
        log(f"clip {index + 1}/{clips} {clip.name}: {plan.edge_case} map={plan.map} traffic={plan.traffic} "
            f"weather={plan.weather} tod={plan.time_of_day_h:.1f}h {plan.duration_s:.0f}s")
        started = time.time()
        try:
            code = int(runner(argv))
        except Exception as exc:  # a crashed clip is kept and marked, the session goes on
            log(f"clip {clip.name}: collector raised {type(exc).__name__}: {exc}")
            code = 99
        qc = quality_check(clip, plan, exit_code=code)
        info: dict[str, Any] = {"collector_exit": code, "argv": argv, "started_wall": started}
        if scenario is not None:
            info["scenario"] = {"hash": _sg.scenario_hash(scenario), "family": scenario["family"],
                                "bucket": _sg.bucket_of(scenario), "file": SCENARIO_FILE}
        entry: dict[str, Any] = {"dir": clip.name, "edge_case": plan.edge_case, "map": plan.map,
                                 "quality": qc["quality"], "exit": code}
        if scenario is not None:
            entry["scenario_hash"] = info["scenario"]["hash"]
        if route is not None:
            measure = measure_clip(clip, route)
            info["route_measure"] = measure
            info["route_plan_file"] = str(route_file)
            entry["long_route_planned"] = plan.long_route
            entry["route_measure"] = measure
            route_measures.append(measure)
            log(f"clip {clip.name}: route driven {measure['driven_m']:.0f} of {measure['planned_m']:.0f} m, "
                f"highway {measure['highway_fraction']:.0%}, far end {'reached' if measure['far_end_reached'] else 'NOT reached'}, "
                f"loop {'closed' if measure['loop_closed'] else 'not closed'}")
        if plan.long:
            verdict = route_verdict(plan, code, qc, info.get("route_measure"))
            info["route_verdict"] = verdict
            entry["route_verdict"] = verdict
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            if verdict in VERDICT_DELIVERED:
                long_delivered[plan.long_route] += 1
            log(f"clip {clip.name}: long clip {verdict} (planned {plan.long_route})")
        driver = clip / ROUTE_DRIVER_FILE
        if route is not None and driver.is_file():
            try:
                info["route_driver"] = json.loads(driver.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info["route_driver"] = None
        write_tags(clip, plan, qc, info, gfx=gfx)
        log(f"clip {clip.name}: {qc['quality']} {'; '.join(qc['reasons']) or 'ok'}")
        results.append(entry)
        _save()
        if after_clip is not None:
            halt = after_clip(clip, plan, code, qc)
            if halt:
                stop_reason = str(halt)
                log(f"session stop reason={stop_reason}")
                _save()
                break
    return session
