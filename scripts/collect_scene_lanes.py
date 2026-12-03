#!/usr/bin/env python3
"""Record scene-net strips while BeamNG's AI drives.

Tech is already running. This attaches to port 25252 (config/tech.yaml),
does not launch the game, and does not call BeamNGpy.close().

The AI mode is ``span`` with lane keeping and a speed limit that changes
every three minutes. ``--waypoints`` switches to manual targets, one name
at a time, still traffic-free. The level is whatever is loaded. Start on
west_coast_usa. Reloading a map is a separate ``--reload-level`` and
replaces the current session.

Each tick writes one lossless file per camera, exactly the array BeamNG
returned (PNG for uint8, otherwise ``.npy``). Cameras stay in separate
folders. ``state.jsonl`` holds the raw timestamps, ``dt_s``, and the camera
pose and intrinsics. Lane targets go in ``gt.jsonl``. Nothing here resizes,
stitches, or draws on the frames. The trainer does that when it loads.

The scene net does not assume a fixed rate. Ground-truth lane targets are the
road network at 5/10/20/30 m plus heading error, same geometry as the
live log's 8 m sample. Uncompressed uint8 for the yaml rig at 10 Hz is
about 231.7 GB/h. The run stops if the data disk drops under 20 GB free.

The output directory is resumable. A second start appends strips and keeps
counting until ``--minutes`` is reached.

Excursions (weaves, lane changes, recoveries) are on unless
``--no-excursions``. ``--maps`` rotates whole segments. The first minute
is a smoke collect: if those PNGs do not decode, the process stops.
``--check-maps`` loads each level as a scenario and exits without recording.

    py -3 scripts\\collect_scene_lanes.py --check-maps --list-levels
    py -3 scripts\\collect_scene_lanes.py --check-maps --maps west_coast_usa,italy,east_coast_usa
    py -3 scripts\\collect_scene_lanes.py --minutes 120 --maps west_coast_usa,italy,east_coast_usa --segment-min 12 --smoke-s 60

IQU45 smoke for brake lights and per-tick signals. Tech is already
running and ``GVD_DATA_DIR`` is the data disk. One minute is the shortest
schedule; create the STOP file after ``collect smoke ok`` to end early.
``signals.jsonl`` has one row per ``state.jsonl`` ``t``: the raw
``get_map_node_signals`` payload, or ``{t, err}`` when the API is missing.
Non-null ``traffic`` rows (2 Hz) carry ``pos``, ``vel``, ``dir``, ``name``,
and ``brake_lights`` for every non-player object. ``brake_lights`` is that
vehicle's Electrics value when the attach worked, otherwise null. A null
is masked, not lights off. The collector logs the reason once
(``collect traffic electrics:``). Lua-spawned ``gvd_traffic_*`` cars are
scenetree objects, not connected beamngpy Vehicles, so the attach may
fail; that log is the IQU45 proof of whether it works. Follow-up, not
this collect: connect each traffic vehicle via beamngpy, then attach
Electrics. Do not copy the ego lamp onto other rows. Also expect
``raw/main_depth``, ``raw/main_sem``, ``raw/wide_depth``, ``raw/wide_sem``,
and ``sem_classes.json``. LiDAR and radar stay off.

    py -3 scripts\\collect_scene_lanes.py --minutes 1 --no-excursions --traffic 2 --smoke-s 15 --ctl-probe-every 1

West-coast spawns skip roads whose next 300 m has painted lanes on less than
``--min-paint-cov`` of the probes (default 0.5, 0 disables). The weave guard
(on; ``--no-weave-guard`` turns it off) keeps weaves off unpainted stretches
and junctions, and ends an excursion when its 60 m set_line window runs out.
Excursions start after a cruise gap (``--excursion-gap-min-s`` and
``--excursion-gap-max-s``, both default ``CRUISE_S`` = 60 s). Each gap is
one uniform draw from ``--excursion-seed`` (default 0), taken again only
when the clock returns to cruise. With either gap flag set, that clock
is the same object for the whole run: a spawn, respawn, segment load, or
stall recover keeps the elapsed cruise, the armed gap, and the lane-change
count. A teleport during a move ends it in cruise (one new draw). With the
flags absent, each of those points starts a new 60 s clock, as before.
Every 4th start may be a lane change on a road with two or more lanes.

The ego car is ``--ego-model`` (default ``sbr``, the Hirochi eSBR electric)
with ``--ego-config`` (default ``EGO_CONFIG_DEFAULT``, a .pc path; empty is the
model's default config). The camera rig in ``config/cameras.yaml`` was
calibrated on the etk800; another ego model logs a warning, its mounts are
unproven. A ``--segment-min`` chunk switch or a ``--respawn-min`` teleport
waits for cruise and the end of the settle window, at most 30 s
(``collect boundary_defer``).

Row fields in ``state.jsonl`` written by this collector, besides the frame data:

* ``settle``: true for the first 3 s of recorded rows after a spawn, a
  teleport, a recover, or a level load. Steering is still saturated there.
* ``recover``: true on the first row after a recover teleport (one row).
* ``stall``, ``stall_s``: the car is under 1 m/s while the AI should move,
  and for how long so far. A stop at a sign is a short stall.
* ``impact``, ``impact_decel_mps2``: the speed fell faster than 15 m/s^2
  since the previous tick. The excursion is aborted; 2 s stopped respawns.
* ``spawn_type``, ``spawn_paint_cov``: the west-coast spawn kind and its
  measured paint coverage ahead (null when not measured).
* ``ego.up``: the State sensor's up vector. ``ego.damage``: Damage sensor total.
* Control inputs (``python/collect/control_log.py``), after the keys above:
  ``ego.vel``, ``ego.sim_t``; ``wheel.steer_angle_deg`` and
  ``pedals.throttle_applied``/``brake_applied``/``parkingbrake``/``clutch``
  (electrics, every tick); ``wheel.steer_ai`` and ``pedals.*_ai``, ``imu``,
  ``ai_in_src`` (one vehicle-Lua probe every ``--ctl-probe-every`` ticks, null
  on the others). ``*_ai`` is the AI controller's command, and that controller
  uses information the cameras do not see. ``veh`` (electrics whitelist),
  ``ai_cmd`` (the AI commands this collector sent), ``road`` (fields already
  computed for ``gt``), ``traffic`` (2 Hz, null on other rows; each
  non-player object has ``pos``, ``vel``, ``dir``, ``name``, and
  ``brake_lights``, null when Electrics cannot attach), and
  ``veh_meta`` on the first row after each spawn. The probe and the traffic
  read are sent before the sensor poll and answered in the same game frame,
  so they add no round-trip of their own. A failed read is null; it
  never stops collection. ``signals.jsonl`` is one ``get_map_node_signals``
  payload per recorded tick, or ``{t, err}``. ``--max-file-gib`` stops with
  exit 7 (``file_cap``).

``impacts.jsonl`` beside ``state.jsonl`` has one ``{"kind": "impact", "t",
"i", "pre_t0", "pre_i0", ...}`` line per impact and one ``{"kind":
"impact_end", "t", "how"}`` line when it ends (``respawn``, ``drove_on``, or
the abort reason). ``t`` matches the row ``t`` exactly; ``i`` is the row index
the writer was expected to assign (``i_row`` ``impact``). When the impact
tick itself is not written (the same tick aborts on damage, or the writer
queue is full), ``i`` is the last written row before it and ``i_row`` is
``previous``; ``t`` is still the impact time. ``pre_t0`` is the first row
of the 3 s run-up (PRE_IMPACT_S). ``abort_t0`` is the row t where the
current abort phase began when the impact lands in an abort, else null.
The trainer (``--mask-events``) masks from the earliest of those to the
last row before the next respawn (recover / new settle run), past
``impact_end``; rows are masked, never deleted.
``impacts.jsonl`` is not a complete crash list: it only sees a longitudinal
speed drop, so a sideswipe or a scrape that keeps the speed is missed, and a
gap between ticks over 0.5 s (a stalled loop, a teleport) is never scored.

The spawn deck logs ``select_ms`` on every spawn and a ``collect spawn mix``
line with the per-kind counts, cross-kind and best-seen fallbacks each
minute. The same summary is ``spawn_mix`` in both collect.json files.

``--min-live-yield`` (default 0, off) watches the share of moving, non-settle
rows whose painted label is valid 10 m ahead, over the last 60 s of them.
Under the threshold it cuts: on west coast it takes the next deck spawn,
elsewhere it skips to the next scheduled segment. Rows already written stay;
the clock is not rolled back, so no recorded minute is lost and the cut does
not count toward the 20% recover budget. Each cut is a ``collect low_yield``
line and a ``cuts.jsonl`` record with the reason, position, the road the car
is on and the spawn road. After 3 cuts in a row the guard pauses until a full
window reads at or above the threshold, so it cannot respawn forever.
Trade-off: the guard keeps only roads the current painted labeler already
handles (bridges whose edge line is not a decal, tunnels, dirt). It biases
the data toward those roads, and a labeler fix later would have found
labels on the stretches it cut.

The deck also counts how often each spawn road is picked and its share of
recorded seconds: ``road_repeats`` in both collect.json files (carried over
when a run resumes from collect.json) and ``collect spawn repeats`` lines at
the end of the run. A road picked 3 or more times is flagged. On resume the
roads collect.json already lists are skipped, so the reseeded deck does not
start over on them. ``collect spawn types`` lines at the end of the run (and
``spawn_types`` in collect.json) count picks as city/highway/ramp/bridge/
tunnel, deck spawns and recheck respawns apart.

Spawn safety (west coast):

* When every deck road is used, a ``collect deck exhausted ...`` line is
  printed once, ``deck_exhausted`` goes into both collect.json files, and the
  car keeps driving its current spawn: no respawn, no stop. A stall then
  falls back to the old stationary recover.
* ``--traffic-ahead-m`` / ``--traffic-behind-m`` (60 / 40) place the two
  companion cars that far ahead and behind along the road walk, facing the
  direction of travel. A walk that cannot reach the distance uses the
  farthest point it reached; under 8 m the car is not spawned. Each spawn
  logs a ``collect traffic`` line, with any fallback.
* ``--stall-respawn-s`` (20; 0 is the old 10 s stationary abort and recover)
  respawns from the deck after that many seconds under 1 m/s (the
  stationary detector), outside the first 3 s after a spawn. The 10 s
  stationary abort waits for it. Each one is a ``collect stall_respawn`` line
  and a ``cuts.jsonl`` record with ``reason=stall_respawn``. Three stall
  respawns in a row with no recorded row fall back to the stationary abort.

Stops: every run that started recording ends with exactly one ``collect stop
reason=<reason> code=<exit> done_s=.. target_s=..`` line, ``stop_reason`` /
``stop_detail`` / ``stop_code`` in both collect.json files, and a non-zero
exit when it stops before ``target_s`` (the stop file, ``reason=requested``,
keeps exit 0). A segment end never stops the run: a segment that never drove
moves on to the next one, and a used-up schedule wraps the map rotation;
only ``--no-progress-ends`` (5) segment ends in a row with no recorded row
stop it, ``reason=no_progress``, exit 6.

Code pin: the first log line is ``collect code_sha=<sha> code_dirty=<true|false|
unknown> argv=<json list>`` (``git rev-parse HEAD`` and ``git status
--porcelain`` in this checkout; ``unknown`` when git fails). The same
``code_sha`` / ``code_dirty`` / ``argv`` go into both collect.json files and
the heartbeat.

Heartbeat: ``<GVD status>/collect_heartbeat.json`` (E:/GVD_data/status on
the driving PC), rewritten every 30 s and once at the stop: ``pid``, ``t``,
``time``, ``done_s``, ``target_s``, ``segment``, ``last_line``, ``state``
(running or stopped), ``reason``, ``code``, ``out``.

``--recheck-cov-min N`` (default 0, off; west coast with ``--min-paint-cov``
above 0) reruns the spawn paint-coverage probe every N minutes of a spawn,
from the nearest road to the car along its heading. The AI leaves the 300 m
it was picked on within minutes. Under ``--min-paint-cov`` the car takes the
next deck spawn. Rows are never dropped. Every recheck, kept or not, is a
``collect recheck_cov`` line and a ``cuts.jsonl`` record with
``reason=recheck_cov``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.data.raw_frames import controls_from_state
from python.collect.spawn_mix import clamp_speed_range, spawn_roads_path, traffic_count
from python.collect import control_log
from python.collect.boundary import BoundaryDefer, CarryOver, boundary_wait_reason
from python.collect.level_session import EGO_CONFIG_DEFAULT, EGO_MODEL_DEFAULT

SPEEDS_MPS = (8.0, 11.0, 14.0, 17.0, 10.0)
SPEED_HOLD_S = 180.0
WAYPOINT_HOLD_S = 180.0
DISK_CHECK_S = 10.0
# No picture from any camera for this long is a dead attach, not a slow disk.
ALL_CAM_STALE_S = 10.0


def speed_at(elapsed_s: float, speeds: tuple[float, ...] = SPEEDS_MPS) -> float:
    if not speeds:
        return 10.0
    index = int(max(0.0, float(elapsed_s)) // SPEED_HOLD_S) % len(speeds)
    return float(speeds[index])


def waypoint_at(elapsed_s: float, names: tuple[str, ...]) -> str | None:
    if not names:
        return None
    index = int(max(0.0, float(elapsed_s)) // WAYPOINT_HOLD_S) % len(names)
    return names[index]


def ai_commands(speed_mps: float, waypoint: str | None, *, traffic: bool = False) -> list[str]:
    """Vehicle-Lua lines. Span is traffic-free. Traffic uses the traffic AI."""
    speed = float(speed_mps)
    if traffic and not waypoint:
        return [
            'ai.setMode("traffic")',
            'ai.driveInLane("on")',
            'ai.setSpeedMode("limit")',
            f"ai.setSpeed({speed})",
        ]
    if waypoint:
        safe = str(waypoint).replace("\\", "").replace('"', "")
        return [
            'ai.setMode("manual")',
            'ai.driveInLane("on")',
            'ai.setSpeedMode("limit")',
            f"ai.setSpeed({speed})",
            f'ai.setTarget("{safe}")',
        ]
    return [
        'ai.setMode("span")',
        'ai.driveInLane("on")',
        'ai.setSpeedMode("limit")',
        f"ai.setSpeed({speed})",
    ]


def directory_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for path in root.rglob("*"):
        if path.is_file():
            try:
                total += int(path.stat().st_size)
            except OSError:
                continue
    return total


def format_disk_line(
    elapsed_s: float,
    nbytes: int,
    free_bytes: int | None = None,
    *,
    ceiling_gb_per_hour: float | None = None,
    hz: float | None = None,
) -> str:
    minutes = max(elapsed_s, 1e-6) / 60.0
    mb = nbytes / (1024.0 * 1024.0)
    measured_gb_h = (nbytes / max(elapsed_s, 1e-6)) * 3600.0 / (1024.0 ** 3)
    line = (
        f"collect t={elapsed_s / 60.0:.1f} min disk={mb:.1f} MB "
        f"rate={mb / minutes:.2f} MB/min measured={measured_gb_h:.2f} GB/h"
    )
    if ceiling_gb_per_hour is not None:
        line += f" ceiling={float(ceiling_gb_per_hour):.1f} GB/h"
    if free_bytes is not None:
        line += f" free={free_bytes / (1024.0 ** 3):.1f} GB"
    if hz is not None:
        line += f" hz={float(hz):.2f}"
    return line


def tick_sleep_s(elapsed_tick_s: float, period_s: float = 0.1) -> float:
    """Sleep only the remainder of the plan period. A slow tick does not add another."""
    return max(0.0, float(period_s) - max(0.0, float(elapsed_tick_s)))


def achieved_hz(frames: int, elapsed_s: float) -> float:
    return float(frames) / max(float(elapsed_s), 1e-6)


_SEGMENT_ENV = (("", ""), ("0.35", "clear"), ("0.7", ""), ("0.2", "rain"), ("0.55", "fog"))


def segment_env(index: int) -> tuple[str, str]:
    """Weather and time of day for this segment. The first segment leaves the sky."""
    return _SEGMENT_ENV[int(index) % len(_SEGMENT_ENV)]


def format_queue_line(stats: dict | None) -> str:
    stats = stats or {}
    return (
        f"queue={int(stats.get('queue_depth') or 0)} "
        f"peak={int(stats.get('queue_peak') or 0)} "
        f"dropped={int(stats.get('dropped_frames') or 0)}"
    )


def load_progress(path: Path) -> float:
    if not path.is_file():
        return 0.0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0.0
    try:
        return max(0.0, float(raw.get("done_s") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def save_progress(path: Path, done_s: float, target_s: float, extra: dict[str, Any] | None = None) -> None:
    """``done_s``/``target_s`` (what a resume reads), plus ``extra`` keys for the record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"done_s": float(done_s), "target_s": float(target_s)}
    payload.update(dict(extra or {}))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def place_excursion_clock(clock, *, persist: bool, fresh):
    """Segment load, teleport, respawn, or stall recover.

    ``persist`` is false when the gap flags are absent: ``fresh()`` is a new
    clock, which is what main does (cruise timer and lane-change count restart).
    ``persist`` is true when either gap flag was set: the same clock stays.
    ``ExcursionClock.relocate`` keeps elapsed cruise, the armed gap, and
    ``_kind``. A move in progress ends in cruise (one new draw). A cruise
    is not zeroed.
    """
    if not persist:
        return fresh()
    clock.relocate()
    return clock


class _ExcursionGapAction(argparse.Action):
    """Record that the user passed a gap flag. The default value is not a pass."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.excursion_gap_set = True


def build_parser() -> argparse.ArgumentParser:
    from python.collect.excursion import CRUISE_S, excursion_seed

    parser = argparse.ArgumentParser(description="Record AI driving strips with GT lane targets")
    parser.set_defaults(excursion_gap_set=False)
    parser.add_argument("--minutes", type=float, default=45.0, help="Stop after this much driving. 0 with --until-disk runs to the 20 GB floor.")
    parser.add_argument("--until-disk", action="store_true", help="Ignore the clock. Stop only under 20 GB free.")
    parser.add_argument("--map", default="", help="Level to load. Empty keeps the current level.")
    parser.add_argument(
        "--clip-s",
        type=float,
        default=0.0,
        help="Clip mode: stop after this many seconds of driving (overrides --minutes and its 60 s floor). 0 is off.",
    )
    parser.add_argument(
        "--cam-transport",
        default="shmem",
        choices=["shmem", "socket"],
        help="shmem (default): cameras stream through BeamNG.tech shared memory. "
        "socket: fallback, pictures come back in the PollCamera reply (slower, always serial).",
    )
    parser.add_argument(
        "--cam-fetch",
        default="parallel",
        choices=["parallel", "serial"],
        help="parallel (default): read + decode the shared-memory cameras on a thread pool, "
        "one reading per camera per tick. serial: one after another.",
    )
    parser.add_argument(
        "--gt-thin",
        default="auto",
        choices=["auto", "off"],
        help="auto: depth/sem drop to every other frame while the loop runs behind 10 Hz. off: always full rate.",
    )
    parser.add_argument("--route", default="span", choices=["span", "waypoints", "random"])
    parser.add_argument(
        "--speed-min", type=float, default=None,
        help="Clamp every spawn-type speed range to this floor. Unset: the spawn type's range (8 m/s off the deck).",
    )
    parser.add_argument(
        "--speed-max", type=float, default=None,
        help="Clamp every spawn-type speed range to this ceiling. Unset: the spawn type's range (17 m/s off the deck).",
    )
    parser.add_argument("--cameras", default="", help="Comma list. Empty keeps every camera at its plan rate.")
    parser.add_argument(
        "--attach-only",
        default="",
        help=(
            "Comma list of cameras to attach. Empty attaches every yaml camera. "
            "A cam-count GPU sweep MUST use this (and --cameras with the same list): "
            "--cameras alone still attaches all yaml cameras, so BeamNG keeps rendering them."
        ),
    )
    parser.add_argument(
        "--profile-stages",
        action="store_true",
        help=(
            "Log perf_counter sub-spans on ticks.jsonl (fetch/decode/sig/gt, "
            "veh_poll/lights, signals_s, label_s, cap_how counts, q/q_after). "
            "Timing uses time.perf_counter, not monotonic. Also on if GVD_PROFILE_STAGES=1."
        ),
    )
    parser.add_argument(
        "--other-probe",
        action="store_true",
        help=(
            "PROBE ONLY (gvd/swarm2-otherprobe): split other_s into ob_<block>_s sub-block timers, GC pauses and "
            "loop-thread CPU on ticks.jsonl. Implies --profile-stages. Also on if GVD_OTHERPROBE=1. "
            "GVD_OTHERPROBE_GIL=1 adds a 1 ms watchdog thread (GIL lateness)."
        ),
    )
    parser.add_argument("--rates", default="", help="Overrides, for example main=10,rear=1")
    parser.add_argument(
        "--traffic",
        nargs="?",
        const=1,
        default=None,
        type=int,
        help="Companion AI cars ahead and behind. West coast defaults to 2. 0 disables them.",
    )
    parser.add_argument(
        "--respawn-min",
        type=float,
        default=0.0,
        help="On west_coast_usa, teleport to a new stratified spawn after this many minutes.",
    )
    parser.add_argument("--time-of-day", default="", help="BeamNG 0-1 time (0 noon, 0.5 midnight), or a clock hour above 1. Empty leaves the sky.")
    parser.add_argument("--weather", default="", help="clear, rain, or fog. Empty leaves the weather.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Strip folder. Default: GVD_DATA_DIR/scene_lanes or E:\\GVD_data\\scene_lanes.",
    )
    parser.add_argument(
        "--data-dir",
        default="",
        help="Override GVD_DATA_DIR for this process. Refuses C: and D:.",
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--waypoints",
        default="",
        help="Comma-separated BeamNG waypoint names. Empty stays in span mode.",
    )
    parser.add_argument(
        "--reload-level",
        default="",
        help="Load this level before driving. Empty keeps the level that is already running.",
    )
    parser.add_argument(
        "--maps",
        default="",
        help="Comma-separated levels to rotate. Empty keeps the current level.",
    )
    parser.add_argument(
        "--segment-min",
        type=float,
        default=12.0,
        help="Minutes per segment. Weighted time is split into chunks of this length.",
    )
    parser.add_argument(
        "--map-weights",
        default="",
        help=(
            "Time shares, for example west_coast_usa=0.6. Unlisted maps split the rest. "
            "Each share is cut into --segment-min chunks and rotated. Empty rotates equally."
        ),
    )
    parser.add_argument("--no-excursions", action="store_true", help="Stay centered. Default weaves and lane changes.")
    parser.add_argument(
        "--route-plan",
        default="",
        metavar="FILE",
        help=(
            "JSON route from python/collect/long_route.py (collect_clips.py writes one per long highway clip). "
            "The first spawn is the route's highway end, facing along it, and the AI is driven along the route "
            "(highway to the far end, then the return loop) with rolling set_line windows; span roaming takes over "
            "at the end or when the car leaves the route. Needs --maps to be exactly the route's map. Turns excursions "
            "off and the stall/impact deck respawns off (the stationary abort and recover stays). When a stop is not fixed by the "
            "recover and the segment ends, the respawn is on the route (RESUME_NUDGE_M past the farthest point reached, at "
            "most MAX_RESUMES times), never a deck draw; with none left the clip stops (spawn_failed). --respawn-min is ignored."
        ),
    )
    parser.add_argument(
        "--excursion-gap-min-s",
        type=float,
        default=CRUISE_S,
        action=_ExcursionGapAction,
        help=(
            "Shortest cruise before a weave or lane change, in seconds. "
            f"Default {CRUISE_S:g} (CRUISE_S). Each gap is uniform between this and --excursion-gap-max-s. "
            "Setting either gap flag keeps one clock across spawns; leaving both unset starts a new 60 s clock each time."
        ),
    )
    parser.add_argument(
        "--excursion-gap-max-s",
        type=float,
        default=CRUISE_S,
        action=_ExcursionGapAction,
        help=(
            "Longest cruise before a weave or lane change, in seconds. "
            f"Default {CRUISE_S:g}. min > max or min < 0 is rejected."
        ),
    )
    parser.add_argument(
        "--excursion-seed",
        type=excursion_seed,
        default=0,
        help="Integer seed for the cruise-gap draw. Default 0. Another seed is another sequence. Spawn order does not use it.",
    )
    parser.add_argument("--smoke-s", type=float, default=60.0, help="Collect this many seconds, check PNG decode, then continue. 0 skips the check.")
    parser.add_argument("--no-vary-env", action="store_true", help="Do not change weather or time of day on each segment.")
    parser.add_argument(
        "--max-file-gib", type=float, default=3.5,
        help="Stop with exit 7 (file_cap) when a top-level file in --out reaches this many GiB (1024**3 bytes). Nothing is deleted.",
    )
    parser.add_argument(
        "--ctl-probe-every", type=int, default=1, choices=[1, 2],
        help="Read the AI command, IMU, and input sources every Nth tick. Other rows hold nulls.",
    )
    parser.add_argument(
        "--check-maps",
        action="store_true",
        help="Load each map, print spawn, road edges, and cameras, then exit.",
    )
    parser.add_argument(
        "--dump-roads",
        action="store_true",
        help="Load each map and write E:\\GVD_data\\roads\\<map>.json.gz, then exit.",
    )
    parser.add_argument(
        "--list-levels",
        action="store_true",
        help="With --check-maps, print installed level names and which have a spawn table, then exit.",
    )
    parser.add_argument(
        "--min-paint-cov",
        type=float,
        default=0.5,
        help=(
            "West coast: skip a spawn whose next 300 m has a painted lane 10 m ahead on less than "
            "this share of the 10 m probes. 0 disables."
        ),
    )
    parser.add_argument(
        "--weave-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Start no weave with paint on under half the lookaheads or a side road within 40 m, "
            "and end an excursion before its 60 m line runs out. On by default; --no-weave-guard turns it off."
        ),
    )
    parser.add_argument(
        "--ego-model",
        default=EGO_MODEL_DEFAULT,
        help=f"Ego vehicle model for every spawn (default {EGO_MODEL_DEFAULT}, the Hirochi eSBR electric).",
    )
    parser.add_argument(
        "--ego-config",
        default=EGO_CONFIG_DEFAULT,
        help=f"Ego part config (.pc path) for every spawn; empty uses the model's default (default {EGO_CONFIG_DEFAULT}).",
    )
    parser.add_argument(
        "--min-live-yield",
        type=float,
        default=0.0,
        help=(
            "Cut the spawn (west coast) or the segment when under this share of the last 60 s of "
            "moving rows has a painted label 10 m ahead. 0 (default) is off. Frames are kept."
        ),
    )
    parser.add_argument(
        "--traffic-ahead-m",
        type=float,
        default=60.0,
        help="Companion car ahead of the ego, in meters along the road. Unreachable: the farthest valid spot.",
    )
    parser.add_argument(
        "--traffic-behind-m",
        type=float,
        default=40.0,
        help="Companion car behind the ego, in meters along the road. Unreachable: the farthest valid spot.",
    )
    parser.add_argument(
        "--no-impact-respawn",
        action="store_true",
        help=(
            "Keep driving after a logged impact (old behaviour). Default: respawn from the deck on the "
            "next tick (recover in place off the west coast deck), so a damaged car is never recorded."
        ),
    )
    parser.add_argument(
        "--stall-respawn-s",
        type=float,
        default=20.0,
        help=(
            "West coast: respawn from the deck after this many seconds stationary (under 1 m/s), "
            "outside the 3 s settle. 0 keeps the 10 s stationary abort and recover."
        ),
    )
    parser.add_argument(
        "--no-progress-ends",
        type=int,
        default=5,
        help="Stop (reason=no_progress, exit 6) after this many segment ends in a row with no recorded row. 0 never stops.",
    )
    parser.add_argument(
        "--static-signs",
        action="store_true",
        help=(
            "Training-only: read TSStatic stop/yield meshes into static_signs.json. "
            "Off by default. Every allowlist stem is still an unverified guess, so leave this "
            "off until a real scenetree dump has been checked."
        ),
    )
    parser.add_argument(
        "--chase-cam",
        action="store_true",
        help=(
            "Also record the recording-only chase camera (cameras.yaml chase_camera: behind and above the "
            "ego, RGB + depth + sem at chase_hz) into raw/chase*. Never in the strip or the model."
        ),
    )
    parser.add_argument(
        "--spawn-seed",
        type=int,
        default=None,
        help="West coast: seed for the spawn deck shuffle (clip mode passes one per clip). Unset: seed 0 as before.",
    )
    parser.add_argument(
        "--spawn-kind",
        default=None,
        choices=["city", "highway", "ramp"],
        help="West coast: draw spawns from this road kind only (clip mode: ramp for merges). Unset: the 40/35/25 mix.",
    )
    parser.add_argument(
        "--recheck-cov-min",
        type=float,
        default=0.0,
        help=(
            "West coast: every N minutes, rerun the spawn paint-coverage probe from the car's road and "
            "heading, and respawn from the deck when it is under --min-paint-cov. 0 (default) is off. "
            "Frames are kept."
        ),
    )
    parser.add_argument(
        "--stepped",
        action="store_true",
        help=(
            "Pause BeamNG (set_deterministic + pause) and advance each 0.1 s tick with control.step(N, wait=True) "
            "instead of the wall sleep; re-read each camera until two reads match (python/collect/stepped.py). "
            "Off (default): the recording is unchanged."
        ),
    )
    parser.add_argument("--step-fps", type=int, default=60, help="--stepped: set_deterministic fps; steps per tick = 0.1 s x fps (60 -> 6).")
    parser.add_argument("--stepped-max-reads", type=int, default=6, help="--stepped: cap on camera reads per tick; a camera still changing is flagged unsettled.")
    parser.add_argument("--stepped-gap-s", type=float, default=0.1, help="--stepped: wall seconds between settle re-reads (shared-memory re-reads need real time to change).")
    return parser


def recheck_due(recheck_s: float, done_s: float, mark_s: float) -> bool:
    """True when ``recheck_s`` (> 0) seconds of driving passed since the spawn or the last recheck."""
    return float(recheck_s) > 0.0 and float(done_s) - float(mark_s) >= float(recheck_s) - 1e-9


def stall_respawn_due(stall_respawn_s: float, slow_s: float, since_spawn_s: float, can_respawn: bool) -> bool:
    """True when a stall respawn should fire: on, a deck to draw from, past the settle, stalled long enough."""
    from python.collect.liveness import SETTLE_FLAG_S

    return (
        float(stall_respawn_s) > 0.0
        and bool(can_respawn)
        and float(since_spawn_s) >= SETTLE_FLAG_S
        and float(slow_s) >= float(stall_respawn_s) - 1e-9
    )


def defer_stationary(why: str, stall_respawn_s: float, slow_s: float, can_respawn: bool) -> str:
    """Hold the 10 s ``stationary`` abort while a later stall respawn can still handle it."""
    if why == "stationary" and float(stall_respawn_s) > 0.0 and can_respawn and float(slow_s) < float(stall_respawn_s):
        return ""
    return why


def recheck_plan(cov: float | None, min_cov: float) -> str:
    """``respawn`` when a scored recheck is under ``min_cov``, else ``keep`` (no road found keeps)."""
    if cov is None:
        return "keep"
    return "respawn" if float(cov) < float(min_cov) else "keep"


def recheck_record(
    *,
    t: float,
    i: int | None,
    segment: str,
    map_name: str | None,
    spawn_type: str | None,
    spawn_road: str | None,
    road: str | None,
    pos: list[float] | None,
    cov: float | None,
    min_cov: float,
    recheck_min: float,
    action: str,
    done_s: float,
    road_type: str | None = None,
    new_spawn_road: str | None = None,
    new_road_type: str | None = None,
) -> dict[str, Any]:
    """One ``cuts.jsonl`` line for a coverage recheck. ``new_*`` name the respawn, if any."""
    return {
        "kind": "recheck",
        "reason": "recheck_cov",
        "t": round(float(t), 6),
        "i": i,
        "segment": segment,
        "map": map_name or None,
        "spawn_type": spawn_type,
        "spawn_road": spawn_road,
        "road": road,
        "pos": pos,
        "paint_cov": None if cov is None else round(float(cov), 4),
        "min_paint_cov": float(min_cov),
        "recheck_min": float(recheck_min),
        "action": action,
        "done_s": round(float(done_s), 3),
        "road_type": road_type,
        "new_spawn_road": new_spawn_road,
        "new_road_type": new_road_type,
    }


def paint_share(tech: dict[str, Any] | None) -> float:
    """Share of the painted lookaheads (5/10/20/30 m) with a valid lane center."""
    from python.debug.lane_targets import LOOKAHEADS_M, SLOT_CENTER, lookahead_slot

    valid = list((tech or {}).get("lane_gt_valid") or [])
    idx = [lookahead_slot(k, SLOT_CENTER) for k in range(len(LOOKAHEADS_M))]
    slots = [valid[i] for i in idx if i < len(valid)]
    try:
        return sum(1.0 for value in slots if float(value) > 0.5) / float(len(idx))
    except (TypeError, ValueError):
        return 0.0


def weave_guard_reason(share: float, fork_m: float | None, min_share: float, junction_m: float) -> str:
    """``open``, ``paint_ahead`` (too little paint ahead), or ``junction_ahead``."""
    if float(share) < float(min_share):
        return "paint_ahead"
    if fork_m is not None and float(fork_m) < float(junction_m):
        return "junction_ahead"
    return "open"


def label_valid_at(tech: dict[str, Any] | None, ahead_m: float = 10.0) -> bool:
    """True when the label's center slot at ``ahead_m`` is valid."""
    from python.debug.lane_targets import LOOKAHEADS_M, SLOT_CENTER, lookahead_slot

    try:
        k = [float(v) for v in LOOKAHEADS_M].index(float(ahead_m))
        return float(((tech or {}).get("lane_gt_valid") or [])[lookahead_slot(k, SLOT_CENTER)]) > 0.5
    except (IndexError, TypeError, ValueError):
        return False


def low_yield_plan(can_respawn: bool, boundary: float | None, done_s: float, cut_s: float) -> tuple[str, float]:
    """``(action, schedule_cut)`` for a low-yield cut.

    ``respawn``: west coast, the next deck road. ``segment_end``: skip the
    rest of this scheduled piece; like a hard segment end, ``done_s`` stays,
    so the skipped minutes are recorded on later pieces. ``keep``: nothing to
    cut to (no deck and no map rotation).
    """
    if can_respawn:
        return "respawn", float(cut_s)
    if boundary is None:
        return "keep", float(cut_s)
    return "segment_end", float(cut_s) + max(0.0, float(boundary) - (float(done_s) + float(cut_s)))


def polyline_length(points: list[tuple[float, float]] | None) -> float:
    pts = list(points or [])
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def parse_map_weights(text: str) -> dict[str, float]:
    """``west_coast_usa=0.6,italy=0.08`` into a dict. Empty text is no weighting."""
    weights: dict[str, float] = {}
    for part in str(text or "").split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"map weight {item!r} needs name=share")
        name, raw = item.split("=", 1)
        name = name.strip()
        share = float(raw)
        if not name or share < 0.0 or not math.isfinite(share):
            raise ValueError(f"map weight {item!r} is not a positive share")
        weights[name] = share
    return weights


def share_maps(maps: tuple[str, ...], weights: dict[str, float]) -> list[tuple[str, float]]:
    """Time fraction for each map, in ``maps`` order, summing to 1.

    A listed weight is that map's share. Maps without a weight split whatever
    is left. Weights that already sum past 1, with nothing left to split, are
    scaled down.
    """
    explicit = {name: float(weights[name]) for name in maps if name in weights}
    missing = [name for name in maps if name not in weights]
    used = sum(explicit.values())
    if missing:
        left = max(0.0, 1.0 - used)
        each = left / len(missing)
        shares = [(name, explicit.get(name, each)) for name in maps]
        total = sum(share for _name, share in shares)
        if total > 0.0 and abs(total - 1.0) > 1e-6:
            shares = [(name, share / total) for name, share in shares]
        return shares
    scale = used if used > 0.0 else 1.0
    return [(name, explicit.get(name, 0.0) / scale) for name in maps]


# A second stall, tip, or damage hit ends the segment. The remainder of
# that segment is reassigned, not lost. The same reason on three maps, or
# real stall and settle seconds past this much of the plan, end the run.
HARD_SEGMENT_REASONS = ("stationary", "tipped", "damage", "impact")
IMPACTS_FILE = "impacts.jsonl"
CUTS_FILE = "cuts.jsonl"
SIGNALS_FILE = "signals.jsonl"
# An excursion line is WINDOW_M (60 m) long. With --weave-guard the move ends
# this far before the line runs out, instead of driving past its end.
LINE_END_MARGIN_M = 5.0
# A weave with --weave-guard needs this share of the painted lookaheads.
WEAVE_GUARD_PAINT = 0.5
# Rows recorded before saying the Damage sensor never reported.
DAMAGE_WARN_ROWS = 300
SEGMENT_FAIL_MAPS = 3
RECOVER_LOST_FRACTION = 0.20


def segment_fail_action(
    reason: str,
    map_name: str,
    failed: dict[str, set[str]],
    lost_s: float,
    skip_s: float,
    target_s: float,
) -> str:
    """``exit`` or ``continue`` after a segment's second hard abort.

    Records ``map_name`` under ``reason``. Three maps with that reason, or
    real stall and settle seconds past 20% of a finite plan, exit.
    ``skip_s`` is the remainder handed to later segments. It is not lost
    time, so one short segment cannot fail a long plan.
    """
    del skip_s
    bucket = failed.setdefault(str(reason), set())
    bucket.add(map_name or "current")
    if len(bucket) >= SEGMENT_FAIL_MAPS:
        return "exit"
    planned = float(target_s)
    if math.isfinite(planned) and planned > 0.0 and float(lost_s) > RECOVER_LOST_FRACTION * planned:
        return "exit"
    return "continue"


def weighted_pieces(
    maps: tuple[str, ...],
    segment_s: float,
    weights: dict[str, float],
    total_s: float | None,
) -> list[tuple[str, float]]:
    """Chunks of at most ``segment_s`` that sum to each map's share.

    The heaviest map alternates with the others, so a 60% west-coast share
    is several short visits rather than one block at the front. A map whose
    share is already shorter than ``segment_s`` is a single chunk.
    """
    shares = share_maps(maps, weights)
    if total_s is not None and math.isfinite(float(total_s)) and float(total_s) > 0.0:
        cycle = float(total_s)
    else:
        positive = [share for _name, share in shares if share > 1e-9]
        small = min(positive) if positive else 1.0
        cycle = max(1.0, float(segment_s)) / small
    span = max(1.0, float(segment_s))
    budgets = [(name, max(0.0, share) * cycle) for name, share in shares]
    budgets = [(name, dur) for name, dur in budgets if dur > 0.05]
    if not budgets:
        return [(maps[0], span)]

    def _chunks(name: str, budget: float) -> list[tuple[str, float]]:
        pieces: list[tuple[str, float]] = []
        left = float(budget)
        while left > 0.05 and len(pieces) < 10000:
            take = min(span, left)
            if left - take <= 0.05:
                take = left
            pieces.append((name, take))
            left -= take
        return pieces

    heavy_at = max(range(len(budgets)), key=lambda i: (budgets[i][1], -i))
    heavy = _chunks(budgets[heavy_at][0], budgets[heavy_at][1])
    others: list[tuple[str, float]] = []
    for index, (name, dur) in enumerate(budgets):
        if index == heavy_at:
            continue
        others.extend(_chunks(name, dur))
    pieces: list[tuple[str, float]] = []
    heavy_i = 0
    other_i = 0
    while heavy_i < len(heavy) or other_i < len(others):
        if heavy_i < len(heavy):
            pieces.append(heavy[heavy_i])
            heavy_i += 1
        if other_i < len(others):
            pieces.append(others[other_i])
            other_i += 1
    return pieces


def segment_at(
    elapsed_s: float,
    maps: tuple[str, ...],
    segment_s: float,
    weights: dict[str, float] | None = None,
    total_s: float | None = None,
) -> tuple[str, int]:
    """Map name and segment index. Empty maps stay on the loaded level.

    Without weights, each map gets ``segment_s`` and the list repeats.
    With weights, ``weighted_pieces`` rotates those chunks across the plan.
    The index keeps climbing when the cycle repeats.
    """
    if not maps:
        return "", 0
    elapsed = max(0.0, float(elapsed_s))
    if not weights:
        span = max(1.0, float(segment_s))
        index = int(elapsed // span)
        return maps[index % len(maps)], index
    pieces = weighted_pieces(maps, segment_s, weights, total_s)
    cycle_len = sum(dur for _name, dur in pieces) or 1.0
    which = int(elapsed // cycle_len)
    pos = elapsed - which * cycle_len
    acc = 0.0
    for i, (name, dur) in enumerate(pieces):
        acc += dur
        if pos < acc or i == len(pieces) - 1:
            return name, which * len(pieces) + i
    return pieces[-1][0], which * len(pieces) + len(pieces) - 1


def segment_piece(
    index: int,
    maps: tuple[str, ...],
    segment_s: float,
    weights: dict[str, float] | None = None,
    total_s: float | None = None,
) -> tuple[str, int]:
    """Map name of segment ``index`` (the inverse of ``segment_at``'s index)."""
    if not maps:
        return "", 0
    i = max(0, int(index))
    if not weights:
        return maps[i % len(maps)], i
    pieces = weighted_pieces(maps, segment_s, weights, total_s)
    return pieces[i % len(pieces)][0], i


def segment_boundary(
    elapsed_s: float,
    maps: tuple[str, ...],
    segment_s: float,
    weights: dict[str, float] | None = None,
    total_s: float | None = None,
) -> float | None:
    """Schedule time where the current segment index changes. None with no maps."""
    if not maps:
        return None
    elapsed = max(0.0, float(elapsed_s))
    if not weights:
        span = max(1.0, float(segment_s))
        return (int(elapsed // span) + 1) * span
    pieces = weighted_pieces(maps, segment_s, weights, total_s)
    cycle_len = sum(dur for _name, dur in pieces) or 1.0
    which = int(elapsed // cycle_len)
    pos = elapsed - which * cycle_len
    acc = 0.0
    for _name, dur in pieces:
        acc += dur
        if pos < acc:
            return which * cycle_len + acc
    return (which + 1) * cycle_len


def segment_changed(loaded_map: str, loaded_index: int, map_name: str, seg_index: int) -> bool:
    """True when this piece is a new segment.

    Two west-coast chunks are different segments even though the level name
    matches. An empty name is the single-level collect and does not reload.
    Same-map chunks still change segments, but they must respawn rather than
    reload (see ``needs_level_reload``).
    """
    return bool(map_name) and (map_name != loaded_map or seg_index != loaded_index)


# How many times enter_map is tried for a new map before a respawn fallback.
LEVEL_LOAD_ATTEMPTS = 3


def needs_level_reload(loaded_map: str, map_name: str) -> bool:
    """True when this segment is a different map, or the first named map.

    A new chunk on the same map must not call ``enter_map``: that reloads the
    level, and a second load can time out and kill the run (IQU45 30 min
    bughunt, ``west_coast_usa#2``, ``level_load_failed`` / ``TimeoutError``).
    """
    return bool(map_name) and map_name != loaded_map


def continue_after_segment_end(
    done_s: float,
    cut_s: float,
    lost_s: float,
    reason: str,
    map_name: str,
    failed: dict[str, set[str]],
    maps: tuple[str, ...],
    segment_s: float,
    weights: dict[str, float] | None,
    total_s: float,
) -> tuple[str, float, float]:
    """``(action, new_cut_s, skipped_s)`` after a segment's second hard abort.

    ``action`` is ``exit``, ``stop`` (nothing left to rotate to), or
    ``continue``. The unspent remainder is added to the schedule cut so the
    next lookup starts the following piece. ``done_s`` stays put: those
    minutes are still to be collected, on the later segments.
    """
    action = segment_fail_action(reason, map_name, failed, lost_s, 0.0, total_s)
    if action == "exit":
        return "exit", cut_s, 0.0
    planned = None
    if math.isfinite(float(total_s)) and float(total_s) > 0.0:
        planned = float(total_s)
    boundary = segment_boundary(done_s + cut_s, maps, segment_s, weights, planned)
    if boundary is None:
        return "stop", cut_s, 0.0
    skipped = max(0.0, float(boundary) - (float(done_s) + float(cut_s)))
    return "continue", float(cut_s) + skipped, skipped


def decode_issues(root: Path) -> list[str]:
    """Problems that mean the smoke capture cannot be trained on."""
    from python.data.raw_frames import list_raw_images, png_signature_ok

    if not (Path(root) / "state.jsonl").is_file():
        return ["smoke wrote no state.jsonl"]
    images = [path for path in list_raw_images(root) if path.suffix.lower() == ".png"]
    if not images:
        return ["smoke wrote no png frames"]
    bad = [path.name for path in images if not png_signature_ok(path)]
    if bad:
        return [f"unreadable {name}" for name in bad[:8]]
    return []


ROUTE_PLACE_FAIL_SOURCES = ("spawn", "segment", "recheck", "low_yield")


def failed_route_place_message(source: str, map_name: str, err: str) -> str | None:
    """Error string when a route place fails, or None to keep the current pose.

    ``low_yield`` and ``segment`` must not be swallowed: the caller would keep
    driving. stall/impact mid-run still keep the current pose.
    """
    if source in ROUTE_PLACE_FAIL_SOURCES:
        return f"{map_name}: legal spawn pose could not be placed: {err}"
    return None


def start_freeroam(bng: Any, level: str) -> bool:
    """Ask the running session to load ``level``. Does not close BeamNGpy.

    Opening the level does not spawn a car. ``enter_map`` waits, then builds
    a scenario if ``get_player_vehicle_id`` reports that there is no vehicle.
    """
    from python.collect.level_session import queue_level

    return queue_level(bng, level) == ""


def drop_cameras(cams: dict[str, Any] | None) -> None:
    """Detach the previous level's sensors. This does not quit the game."""
    for cam in list((cams or {}).values()):
        fn = getattr(cam, "remove", None)
        if not callable(fn):
            continue
        try:
            fn()
        except Exception:
            continue


def road_for(roads: list[Any], hit: object) -> Any:
    if hit is None:
        return None
    want = str(getattr(hit, "road_id", "") or "")
    for road in roads:
        if str(getattr(road, "road_id", "")) == want:
            return road
    return None


def painted_for(level: str) -> Any:
    """Painted line decals for ``level`` (cached dump, else the level zip under BNG_HOME)."""
    from python.data.data_root import roads_dir
    from python.debug.painted_lanes import PaintedLanes, load_painted_decals

    try:
        lanes = PaintedLanes(load_painted_decals(str(level or ""), roads_dir()))
    except Exception as exc:
        print(f"collect painted lanes {level}: {type(exc).__name__}: {exc}", flush=True)
        lanes = PaintedLanes([])
    print(f"collect painted lanes {level} segments={len(lanes.segs)}", flush=True)
    return lanes


def _line_args(
    pos: Any,
    heading: float | None,
    move: Any,
    hit: object,
    v_plan: float | None,
    paint_lane: tuple[float, float] | None,
    half_width_m: float | None,
) -> Any:
    """Path inputs for the excursion gate and the start: one builder for both.

    The gate passes ``clock.start_move(kind)``, the start the clock's move.
    Everything else is the same tick's car state, painted lane at the car
    (every phase) and ego half width.
    """
    from python.collect.excursion import sent_line_args

    return sent_line_args(
        float(pos[0]), float(pos[1]), heading, move, hit, v_plan,
        paint_lane=paint_lane, half_width_m=half_width_m,
    )


def _log_road_heights(level: str, roads: list[Any], logged: set[str]) -> None:
    """``collect road heights <map> ...`` once per map (see ``road_heights_line``)."""
    if not roads:
        return
    from python.debug.gt_geom import road_heights_line

    line = road_heights_line(level, list(roads), logged)
    if line is not None:
        print(line, flush=True)


def road_lanes(roads: list[Any], hit: object) -> int | None:
    road = road_for(roads, hit)
    if road is None:
        return None
    from python.debug.gt_geom import lane_count

    try:
        return int(lane_count(float(road.width_m)))
    except (TypeError, ValueError):
        return None


def _queue(vehicle: Any, command: object) -> None:
    from python.collect.excursion import is_set_line

    if is_set_line(command):
        _tag, line, cling = command  # type: ignore[misc]
        fn = getattr(getattr(vehicle, "ai", None), "set_line", None)
        if not callable(fn):
            raise RuntimeError("vehicle has no ai.set_line")
        fn(line, cling=cling)
        return
    if not isinstance(command, str):
        raise TypeError(f"unsupported AI command: {command!r}")
    fn = getattr(vehicle, "queue_lua_command", None)
    if callable(fn):
        try:
            fn(command)
            return
        except TypeError:
            fn(command, False)
            return
    raise RuntimeError("vehicle has no queue_lua_command")


def _largest_file(out: Path) -> tuple[str, int] | None:
    """Name and size of the biggest top-level file in ``out`` (logs, cameras.json; PNGs live in subfolders)."""
    best: tuple[str, int] | None = None
    try:
        for entry in os.scandir(out):
            if entry.is_file(follow_symlinks=False):
                size = entry.stat(follow_symlinks=False).st_size
                if best is None or size > best[1]:
                    best = (entry.name, int(size))
    except OSError:
        return None
    return best


def _ask_vehicle(vehicle: Any, chunk: str) -> Any:
    """Vehicle Lua with a reply. Any failure is ``None``; it never stops collection."""
    try:
        return vehicle.queue_lua_command(chunk, True)
    except Exception:
        return None


def _player_vehicle(bng: Any) -> Any:
    """Player vehicle, or ``RuntimeError`` carrying the BeamNGpy text.

    ``BNGError: There is no vehicle`` used to escape because only
    ``RuntimeError`` was caught. The text is preserved either way.
    """
    from python.collect.level_session import player_vehicle, session_text, is_session_error

    try:
        veh, note = player_vehicle(bng)
    except Exception as exc:
        if is_session_error(exc):
            raise RuntimeError(session_text(exc)) from exc
        raise
    if veh is None:
        raise RuntimeError(note or "no vehicle in the running session")
    return veh


def enter_map(
    bng: Any,
    level: str,
    cfg: dict[str, Any],
    cams: dict[str, Any] | None,
) -> Any:
    """Drop the old cameras, start a scenario, then attach every camera.

    The returned object's ``error`` is empty on success and is safe to store
    in ``status/collect.json``. Roads are read only after the scenario starts.
    """
    from python.collect.level_session import OpenedLevel, begin_level, is_session_error, session_text

    drop_cameras(cams)
    try:
        opened = begin_level(bng, level)
    except Exception as exc:
        if is_session_error(exc):
            return OpenedLevel(error=session_text(exc))
        raise
    if opened.error or opened.vehicle is None:
        opened.error = opened.error or "no vehicle after load"
        return opened
    if not opened.roads:
        opened.error = opened.error or "no road network"
        return opened
    try:
        opened.cameras = _attach_cameras(bng, opened.vehicle, cfg)
    except Exception as exc:
        if is_session_error(exc) or isinstance(exc, RuntimeError):
            opened.error = session_text(exc)
            return opened
        raise
    print(f"collect cameras {len(opened.cameras)} ({', '.join(sorted(opened.cameras))})", flush=True)
    # vehicle.state is the State sensor (pos/dir/vel). Steering and pedals live
    # in Electrics, which this collector never attached, so wheel.steer was null.
    try:
        from beamngpy.sensors import Electrics  # type: ignore

        opened.vehicle.sensors.attach("electrics", Electrics())
    except Exception as exc:  # already attached, or an old BeamNGpy
        print(f"collect electrics attach: {type(exc).__name__}: {exc}", flush=True)
    # Damage is its own sensor, not a State or Electrics field. Without it
    # ego.damage was null on every row and the damage abort never fired.
    try:
        from beamngpy.sensors import Damage  # type: ignore

        opened.vehicle.sensors.attach("damage", Damage())
    except Exception as exc:  # already attached, or an old BeamNGpy
        print(f"collect damage attach: {type(exc).__name__}: {exc}", flush=True)
    return opened


def format_check_line(level: str, opened: Any) -> str:
    """One pre-flight line: spawn, edge count, camera count."""
    spawn = getattr(opened, "spawn", None)
    pos = "na" if not spawn else f"({float(spawn[0]):.1f},{float(spawn[1]):.1f},{float(spawn[2]):.1f})"
    source = str(getattr(opened, "spawn_source", "") or "na")
    edges = len(getattr(opened, "roads", None) or [])
    cameras = len(getattr(opened, "cameras", None) or {})
    error = str(getattr(opened, "error", "") or "")
    if not error and (edges < 1 or cameras < 1):
        error = "missing edges or cameras"
    line = f"collect check {level} spawn={pos} source={source} edges={edges} cameras={cameras}"
    if error:
        line += f" error={error}"
    return line


def run_map_checks(
    bng: Any,
    levels: tuple[str, ...] | list[str],
    cfg: dict[str, Any],
    skipped: list[str] | None = None,
) -> int:
    """Load each level, report spawn/edges/cameras, and exit. No recording."""
    from python.data.data_root import logs_dir, use_data_disk

    failed = 0
    cams: dict[str, Any] = {}
    lines = [f"collect skip level {name} (not in this Tech install)" for name in (skipped or [])]
    for level in levels:
        opened = enter_map(bng, level, cfg, cams)
        cams = dict(getattr(opened, "cameras", None) or {})
        line = format_check_line(level, opened)
        print(line, flush=True)
        lines.append(line)
        if opened.error or not opened.roads or not opened.cameras:
            failed += 1
    drop_cameras(cams)
    if use_data_disk():
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        path = logs_dir() / f"check_maps_{stamp}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"collect check log {path}", flush=True)
    return 2 if failed else 0


def run_road_dumps(
    bng: Any,
    levels: tuple[str, ...] | list[str],
    cfg: dict[str, Any],
    skipped: list[str] | None = None,
) -> int:
    """Load each level and write ``roads/<map>.json.gz``. No recording."""
    from python.collect.road_dump import write_road_dump
    from python.data.data_root import roads_dir, use_data_disk
    from python.debug.gt_logger import raw_road_network

    if not use_data_disk():
        print("collect roads need GVD_DATA_DIR (E:\\GVD_data on the driving PC)", flush=True)
        return 2
    failed = 0
    cams: dict[str, Any] = {}
    for name in skipped or []:
        print(f"collect skip level {name} (not in this Tech install)", flush=True)
    for level in levels:
        opened = enter_map(bng, level, cfg, cams)
        cams = dict(getattr(opened, "cameras", None) or {})
        spec, roads, note = raw_road_network(bng)
        if opened.error:
            note = opened.error
        path = write_road_dump(
            roads_dir() / f"{level}.json.gz",
            level=level,
            spawn=getattr(opened, "spawn", None),
            spawn_source=str(getattr(opened, "spawn_source", "") or ""),
            road_network=spec,
            roads=roads,
            note=note,
        )
        edges = len(getattr(opened, "roads", None) or [])
        print(f"collect roads {level} edges={edges} file={path}", flush=True)
        if opened.error or edges < 1 or spec is None:
            failed += 1
    drop_cameras(cams)
    return 2 if failed else 0


def list_installed_levels(bng: Any) -> int:
    """Print every level Tech reports, and whether this repo has a spawn pose for it."""
    from python.collect.level_session import KNOWN_SPAWNS, installed_levels

    names, note = installed_levels(bng)
    if not names:
        print(f"collect level list unavailable ({note})", flush=True)
        return 2
    print(f"collect levels {len(names)}", flush=True)
    for name in sorted(names):
        pose = "known" if name in KNOWN_SPAWNS else "no-spawn-table"
        print(f"collect level {name} {pose}", flush=True)
    return 0


def record_session_failure(status_root: Any, message: str) -> None:
    """Write the session error where ``gvd_status`` already looks."""
    from python.debug.remote_status import write_collect_status

    text = str(message or "session error")
    _write_collect_crash(status_root, text, {})
    write_collect_status(
        status_root,
        {
            "kind": "collect",
            "error": text,
            "driver": "beamng_ai",
            "automatic": True,
            "updated": time.time(),
        },
    )


def _colour(payload: Any) -> Any:
    if isinstance(payload, dict):
        for key in ("colour", "color", "image"):
            if payload.get(key) is not None:
                return payload[key]
    return payload


def camera_outage(
    since: float | None,
    now: float,
    got_any: bool,
    reasons: dict[str, str],
) -> tuple[float | None, str | None]:
    """Start or finish the all-cameras-dead timer.

    ``got_any`` clears it. Otherwise the clock runs from the first empty
    tick, and after ``ALL_CAM_STALE_S`` the message names each camera.
    """
    if got_any:
        return None, None
    start = float(now) if since is None else float(since)
    if float(now) - start <= ALL_CAM_STALE_S:
        return start, None
    detail = ", ".join(f"{cid}={reasons.get(cid, 'missing')}" for cid in sorted(reasons))
    return start, f"every camera stale for >{ALL_CAM_STALE_S:.0f}s ({detail})"


def attached_frames_ready(cams: dict[str, Any], frames: dict[str, Any]) -> bool:
    """True when every attached rig camera returned a picture.

    The first tick often has all-zero buffers. Those are already dropped by
    the reader, so a camera that has not rendered yet is simply absent.
    """
    from python.sensors.cameras import CAM_IDS

    expected = [str(cid) for cid in cams if str(cid) in CAM_IDS]
    if not expected:
        return False
    return all(cid in frames for cid in expected)


STOP_EXIT_EARLY = 6
STOP_EXIT_FILE_CAP = 7
ETK800 = "etk800"
# config/cameras.yaml mounts were drafted and calibrated on this model.
CAMERA_RIG_MODEL = ETK800
from python.collect.excursion import ETK800_HALF_WIDTH_M  # noqa: E402
EGO_WIDTH_RANGE_M = (1.2, 3.0)


def bbox_width_m(box: Any) -> float | None:
    """Vehicle width from ``Vehicle.get_bbox()`` corners: left-right distance, front or rear (larger)."""
    if not isinstance(box, dict):
        return None
    best: float | None = None
    for end in ("front", "rear"):
        a, b = box.get(f"{end}_bottom_left"), box.get(f"{end}_bottom_right")
        try:
            d = math.dist([float(v) for v in list(a)[:3]], [float(v) for v in list(b)[:3]])
        except (TypeError, ValueError):
            continue
        if math.isfinite(d):
            best = d if best is None else max(best, d)
    return best


def vehicle_model(vehicle: Any) -> str | None:
    m = getattr(vehicle, "model", None)
    if m:
        return str(m)
    opts = getattr(vehicle, "options", None)
    if isinstance(opts, dict) and opts.get("model"):
        return str(opts["model"])
    return None


def vehicle_half_width(vehicle: Any) -> tuple[float | None, str]:
    """Ego half width for the weave lane-edge rule, read once per spawned vehicle.

    ``get_bbox()`` first (BeamNG's world bbox, which includes the mirrors).
    When that fails or is out of EGO_WIDTH_RANGE_M, an etk800 uses its known
    1.8 m and says so; any other model returns None and the run stops with
    ``vehicle_width``. There is no silent default.
    """
    fn = getattr(vehicle, "get_bbox", None)
    if callable(fn):
        try:
            width = bbox_width_m(fn())
        except Exception as exc:
            note = f"bbox failed: {type(exc).__name__}: {exc}"
        else:
            lo, hi = EGO_WIDTH_RANGE_M
            if width is not None and lo <= width <= hi:
                return width * 0.5, f"source=bbox width={width:.2f}m half={width * 0.5:.2f}m"
            note = f"bbox width {'na' if width is None else format(width, '.2f') + 'm'} outside {lo:g}-{hi:g} m"
    else:
        note = "no get_bbox"
    model = vehicle_model(vehicle)
    if model == ETK800:
        half = ETK800_HALF_WIDTH_M
        return half, f"source=etk800 width={2 * half:.2f}m half={half:.2f}m ({note})"
    return None, f"{note}; model={model or 'unknown'} is not {ETK800}, no known width"


_SHA_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def _git_dir(root: Path) -> Path | None:
    """``root/.git``, or where a ``.git`` file (``gitdir: <path>``) points."""
    dot = root / ".git"
    if dot.is_dir():
        return dot
    if dot.is_file():
        text = dot.read_text(encoding="utf-8", errors="replace").strip()
        if text.startswith("gitdir:"):
            return (root / text[len("gitdir:"):].strip()).resolve()
    return None


def _head_from_files(root: Path) -> str | None:
    """HEAD's commit read from ``.git`` directly: HEAD, then a loose ref, then packed-refs.

    For a checkout git will not open (its ownership check fails on a drive
    with no file owners, such as FAT32). Read-only: nothing is written.
    """
    git = _git_dir(root)
    if git is None:
        return None
    head = (git / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
    if _SHA_RE.fullmatch(head):
        return head  # detached
    if not head.startswith("ref:"):
        return None
    ref = head[len("ref:"):].strip()
    common = git
    if (git / "commondir").is_file():  # a linked worktree keeps refs in the main .git
        common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
    for base in (git, common):
        loose = base / ref
        if loose.is_file():
            sha = loose.read_text(encoding="utf-8", errors="replace").strip()
            if _SHA_RE.fullmatch(sha):
                return sha
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[1] == ref and _SHA_RE.fullmatch(parts[0]):
                return parts[0]
    return None


def code_pin(repo: Path | None = None, argv: list[str] | None = None) -> dict[str, Any]:
    """``code_sha``, ``code_dirty`` (bool, or "unknown") and ``argv`` for this run.

    ``git rev-parse HEAD`` first. If git refuses the checkout (its
    safe.directory ownership check), again with ``-c safe.directory=<repo>``
    for this one command; no git config is written. If git still gives
    nothing, HEAD is read from ``.git`` (loose ref or packed-refs) and
    ``code_dirty`` stays "unknown".
    """
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    sha: str = "unknown"
    dirty: Any = "unknown"
    safe = ["-c", f"safe.directory={root.resolve().as_posix()}"]
    for extra in ([], safe):
        try:
            head = subprocess.run(
                ["git", *extra, "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15
            )
            if head.returncode != 0 or not _SHA_RE.fullmatch(head.stdout.strip()):
                continue
            sha = head.stdout.strip()
            status = subprocess.run(
                ["git", *extra, "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=30
            )
            if status.returncode == 0:
                dirty = bool(status.stdout.strip())
            break
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    if sha == "unknown":
        try:
            sha = _head_from_files(root) or "unknown"
        except (OSError, ValueError):
            sha = "unknown"
    full = [sys.executable] + (list(sys.argv) if argv is None else [str(Path(__file__).resolve())] + [str(a) for a in argv])
    return {"code_sha": sha, "code_dirty": dirty, "argv": full}


def pin_line(pin: dict[str, Any]) -> str:
    dirty = pin.get("code_dirty")
    dirty_txt = "unknown" if not isinstance(dirty, bool) else ("true" if dirty else "false")
    return f"collect code_sha={pin.get('code_sha')} code_dirty={dirty_txt} argv={json.dumps(pin.get('argv') or [])}"
STALL_RESPAWN_STREAK = 3
HEARTBEAT_FILE = "collect_heartbeat.json"
HEARTBEAT_S = 30.0


class _LastLine:
    """stdout pass-through that keeps the last non-empty printed line."""

    def __init__(self, inner: Any, run: "RunStop") -> None:
        self._inner = inner
        self._run = run
        self._part = ""

    def write(self, text: str) -> int:
        self._part += str(text)
        if "\n" in self._part:
            lines = [x for x in self._part.split("\n")[:-1] if x.strip()]
            if lines:
                self._run.last_line = lines[-1][:500]
            self._part = self._part.rsplit("\n", 1)[1]
        return self._inner.write(text)

    def flush(self) -> None:
        self._inner.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class RunStop:
    """Why a recording run stopped, and the heartbeat a poller can read."""

    def __init__(self) -> None:
        self.reason: str | None = None
        self.detail = ""
        self.out: Path | None = None
        self.progress_path: Path | None = None
        self.target_s: float | None = None
        self.status_root: Path | None = None
        self.tool = False
        self.last_line = ""
        self.segment: str | None = None
        self.done_s = 0.0
        self.pin: dict[str, Any] = {}
        self.ctl_reads: dict[str, Any] | None = None  # control probe / traffic reply counts
        self._beat_m: float | None = None

    def attach(self, out: Path, progress_path: Path, target_s: float, done_s: float) -> None:
        self.out, self.progress_path, self.target_s, self.done_s = Path(out), Path(progress_path), float(target_s), float(done_s)
        try:
            from python.debug.remote_status import status_dir

            self.status_root = status_dir()
        except Exception:
            self.status_root = None

    def stop(self, reason: str, detail: str = "") -> None:
        """The first reason sticks."""
        if self.reason is None:
            self.reason, self.detail = str(reason), str(detail or "")

    def heartbeat_path(self) -> Path | None:
        return None if self.status_root is None else Path(self.status_root) / HEARTBEAT_FILE

    def beat(self, done_s: float, *, force: bool = False, state: str = "running", code: int | None = None) -> None:
        self.done_s = float(done_s)
        now = time.monotonic()
        if not force and self._beat_m is not None and now - self._beat_m < HEARTBEAT_S:
            return
        self._beat_m = now
        path = self.heartbeat_path()
        if path is None:
            return
        target = self.target_s
        payload = {
            "kind": "collect_heartbeat",
            "pid": os.getpid(),
            "t": time.time(),
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "done_s": round(float(done_s), 3),
            "target_s": None if target is None or target == float("inf") else float(target),
            "segment": self.segment,
            "last_line": self.last_line,
            "state": state,
            "reason": self.reason if state == "stopped" else None,
            "detail": self.detail if state == "stopped" else None,
            "code": code,
            "out": None if self.out is None else str(self.out),
            **self.pin,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            print(f"collect heartbeat write failed: {exc}", flush=True)

    @staticmethod
    def _merge(path: Path, extra: dict[str, Any]) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        raw.update(extra)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"collect stop_reason write failed for {path}: {exc}", flush=True)

    def finish(self, code: int | None) -> int | None:
        """Exactly one ``collect stop reason=`` line; stop_reason in collect.json; non-zero if early."""
        if self.tool or self.progress_path is None or self.target_s is None:
            return code
        done = max(float(self.done_s), load_progress(self.progress_path))
        early = done < float(self.target_s) - 1e-6
        reason = self.reason or ("target_reached" if not early else "unknown")
        if early and code == 0 and reason != "requested":
            code = STOP_EXIT_EARLY
        target_txt = "inf" if self.target_s == float("inf") else f"{self.target_s:.1f}"
        tail = f" {self.detail}" if self.detail else ""
        if self.ctl_reads is not None:  # an all-null probe or traffic run shows here
            c = self.ctl_reads
            print(f"collect ctl_reads pipelined={'true' if c['pipelined'] else 'false'} probes={c['probes']} "
                  f"probe_null={c['probe_null']} traffic_reads={c['traffic_reads']} traffic_null={c['traffic_null']}",
                  flush=True)
        print(f"collect stop reason={reason} code={code} done_s={done:.1f} target_s={target_txt}{tail}", flush=True)
        extra = {"stop_reason": reason, "stop_detail": self.detail or None, "stop_code": code, "stopped": time.time(), **self.pin}
        if self.ctl_reads is not None:
            extra["ctl_reads"] = dict(self.ctl_reads)
        if not self.progress_path.is_file():
            extra = {"done_s": done, "target_s": float(self.target_s), **extra}
        self._merge(self.progress_path, extra)
        if self.status_root is not None and (Path(self.status_root) / "collect.json").is_file():
            self._merge(Path(self.status_root) / "collect.json", extra)
        self.reason = reason
        self.beat(done, force=True, state="stopped", code=code)
        return code


def main(argv: list[str] | None = None) -> int:
    """Run the collector; every recording stop is logged once, recorded, and early stops exit non-zero."""
    run = RunStop()
    old = sys.stdout
    sys.stdout = _LastLine(old, run)
    try:
        run.pin = code_pin(argv=argv)
        print(pin_line(run.pin), flush=True)
        try:
            code = _main(argv, run)
        except BaseException as exc:
            run.stop("exception", f"{type(exc).__name__}: {exc}")
            run.finish(None)
            raise
        return run.finish(code)  # type: ignore[return-value]
    finally:
        sys.stdout = old


def _main(argv: list[str] | None, run: RunStop) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stepped:
        from python.collect.stepped import steps_per_tick

        try:
            steps_per_tick(0.1, args.step_fps)
        except ValueError as exc:
            parser.error(f"--step-fps: {exc}")
    from python.collect.excursion import excursion_gap_bounds, excursion_seed

    try:
        gap_lo, gap_hi = excursion_gap_bounds(args.excursion_gap_min_s, args.excursion_gap_max_s)
        args.excursion_seed = excursion_seed(args.excursion_seed)
    except ValueError as exc:
        parser.error(str(exc))
    args.excursion_gap_min_s, args.excursion_gap_max_s = gap_lo, gap_hi
    from python.collect.level_session import ego_spec, set_ego

    try:
        set_ego(args.ego_model, args.ego_config)
    except ValueError as exc:
        parser.error(str(exc))
    # What the spawns use (set_ego maps an empty --ego-model to the default): the rig,
    # veh_meta and collect.json read this, never the raw flags, so they cannot desync.
    ego = ego_spec()
    from python.data.data_root import (
        DataDriveError,
        check_data_path,
        ensure_cache_dirs,
        scene_lanes_dir,
    )
    from python.data.raw_frames import (
        CAMERA_HZ,
        COLLECT_HZ,
        chase_hz,
        PNG_RATIO_MAX,
        PNG_RATIO_MEAN,
        CameraSchedule,
        RawFrameWriter,
        TrainGtGate,
        camera_sidecar,
        capture_plan,
        frame_nbytes,
        plan_totals,
        yaw_rate_from_dirs,
    )
    from python.collect.tick_log import TICKS_FILE, TickLog
    from python.collect.stepped import settle_frames, stepped_block
    from python.data.capture_stamp import stepped_stamp
    from python.data.raw_queue import RawWriteQueue
    from python.debug.gt_geom import RoadFollow, follow_label, heading_from_dir
    from python.debug.gt_logger import load_road_polys
    from python.debug.lane_targets import tech_from_hit, tech_from_painted
    from python.debug.painted_lanes import LaneTracker, PaintedLanes, load_painted_decals
    from python.sensors.cameras import load_camera_config
    from python.sensors.tech import (
        gvd_to_bng_vehicle,
        load_tech_config,
        open_tech_beamngpy,
        release_tech_beamngpy,
        widen_socket_timeout,
    )

    cfg = load_tech_config()
    host = args.host or str(cfg.get("host") or "localhost")
    port = int(args.port if args.port is not None else cfg.get("port") or 25252)
    if args.data_dir:
        os.environ["GVD_DATA_DIR"] = str(args.data_dir)
    try:
        ensure_cache_dirs()
    except DataDriveError as exc:
        print(f"collect {exc}", file=sys.stderr)
        return 2
    from python.collect.auto_mode import environment_commands, rates_table, speeds_for, stop_file

    names = tuple(part.strip() for part in str(args.waypoints).split(",") if part.strip())
    if args.route == "span":
        names = ()
    elif args.route == "random" and names:
        import random

        bag = list(names)
        random.Random(1).shuffle(bag)
        names = tuple(bag)
    map_names = tuple(part.strip() for part in str(args.maps).split(",") if part.strip())
    try:
        map_weights = parse_map_weights(args.map_weights)
    except ValueError as exc:
        print(f"collect {exc}", file=sys.stderr)
        return 2
    if (args.check_maps or args.dump_roads) and not map_names:
        from python.collect.auto_mode import DEFAULT_MAPS

        map_names = tuple(DEFAULT_MAPS)
    segment_s = max(60.0, float(args.segment_min) * 60.0)
    excursions_on = not bool(args.no_excursions)
    route_driver = None
    if args.route_plan:
        from python.collect.long_route import RouteDriver, load_route_plan

        try:
            route_driver = RouteDriver(load_route_plan(args.route_plan, map_names))
        except ValueError as exc:
            print(f"collect {exc}", file=sys.stderr)
            return 2
        excursions_on = False
    vary_env = bool(map_names) and not bool(args.no_vary_env)
    # Off the spawn deck (other maps) the range is 8-17, clamped to the flags like a spawn type.
    flags_set = args.speed_min is not None or args.speed_max is not None
    base_range, _src, _empty = clamp_speed_range((8.0, 17.0), args.speed_min, args.speed_max)
    speeds = speeds_for(base_range[0], base_range[1])
    cam_rates = rates_table(args.rates, args.cameras)
    until_disk = bool(args.until_disk) or float(args.minutes) <= 0.0
    if args.map:
        args.reload_level = args.map
    out = Path(args.out) if args.out is not None else scene_lanes_dir()
    try:
        check_data_path(out)
    except DataDriveError as exc:
        print(f"collect {exc}", file=sys.stderr)
        return 2
    progress_path = out / "collect.json"
    done_s = load_progress(progress_path)
    clip_s = float(getattr(args, "clip_s", 0.0) or 0.0)
    if clip_s > 0.0:
        # Clip mode (collect_clips): the planned 30-60 s length, not the 60 s floor.
        until_disk = False
        target_s = clip_s
    else:
        target_s = float("inf") if until_disk else max(60.0, float(args.minutes) * 60.0)
    flag = stop_file(out)
    if flag.is_file():
        flag.unlink()
    run.attach(out, progress_path, target_s, done_s)
    if done_s >= target_s:
        print(f"collect already reached {done_s / 60.0:.1f} min in {out}")
        run.stop("target_reached", "already reached before this run")
        return 0
    from python.sensors.rig_overrides import rig_for_model, rig_model, rig_overrides

    # Only a level load spawns the ego model (see ego_spawned below); a single-level
    # run drives the car already there and keeps the base rig.
    rig_for = ego["model"] if (map_names or args.reload_level) else None
    _CAM_TRANSPORT["mode"] = str(getattr(args, "cam_transport", "shmem") or "shmem")
    cam_parallel = str(getattr(args, "cam_fetch", "parallel")) == "parallel"
    _CAM_FETCH["parallel"] = cam_parallel
    attach_only = [part.strip() for part in str(getattr(args, "attach_only", "") or "").split(",") if part.strip()]
    _ATTACH_ONLY["ids"] = frozenset(attach_only) if attach_only else None
    env_prof = str(__import__("os").environ.get("GVD_PROFILE_STAGES", "")).strip().lower()
    _PROFILE_STAGES["on"] = bool(getattr(args, "profile_stages", False)) or env_prof in ("1", "true", "yes", "on")
    env_op = str(os.environ.get("GVD_OTHERPROBE", "")).strip().lower()
    if bool(getattr(args, "other_probe", False)) or env_op in ("1", "true", "yes", "on"):
        _PROFILE_STAGES["on"] = True
        _MARKS.enable(gil_gauge=str(os.environ.get("GVD_OTHERPROBE_GIL", "")).strip() in ("1", "true", "yes", "on"))
        print(f"collect other_probe on gil_gauge={_MARKS._gil_thread is not None}", flush=True)
    print(
        f"collect cameras transport={_CAM_TRANSPORT['mode']} fetch={'parallel' if cam_parallel else 'serial'}"
        f" attach_only={sorted(attach_only) if attach_only else 'all'}"
        f" profile_stages={_PROFILE_STAGES['on']}",
        flush=True,
    )
    base_cam_cfg = load_camera_config()
    cam_cfg = rig_for_model(base_cam_cfg, rig_for)
    camera_rig = rig_model(base_cam_cfg, rig_for)
    camera_overrides = rig_overrides(base_cam_cfg, rig_for)
    chase_spec = cam_cfg.pop("chase_camera", None)
    if args.chase_cam:
        if not isinstance(chase_spec, dict):
            print("collect --chase-cam: config/cameras.yaml has no chase_camera block", file=sys.stderr)
            return 2
        # Recording-only: attached by _attach_cameras, written to raw/chase*, never in CAM_IDS.
        cam_cfg["chase_camera"] = {**chase_spec, "enabled": True}
        cam_rates["chase"] = chase_hz(chase_spec)
    # Disk ceiling: colour, every train_gt depth/sem plane (raw size; PNG ratio
    # unmeasured) and the chase camera when --chase-cam is on.
    plan = capture_plan(cam_cfg, PNG_RATIO_MAX, gt=True)
    totals = plan_totals(plan)
    ceiling_gb = float(totals["png_gb_per_hour"])
    print(
        f"collect resume={done_s / 60.0:.1f} min target={target_s / 60.0:.1f} min out={out} "
        f"mode={'waypoints ' + ','.join(names) if names else 'span traffic-free'}",
        flush=True,
    )
    print(
        f"collect png ratio measured mean={PNG_RATIO_MEAN:.3f} max={PNG_RATIO_MAX:.3f} "
        f"on 85 real frames (tests/fixtures/gt_run*.jpg)",
        flush=True,
    )
    for row in plan:
        print(
            f"collect cam {row['id']} {row['width']}x{row['height']}x{row['channels']} "
            f"@ {row['hz']:.0f} Hz raw={row['uncompressed_bytes']} B "
            f"png={row['png_gb_per_hour']:.2f} GB/h",
            flush=True,
        )
    print(
        f"collect plan png={totals['png_gb_per_hour']:.1f} GB/h "
        f"uncompressed={totals['uncompressed_gb_per_hour']:.1f} GB/h "
        f"stop under 20 GB free",
        flush=True,
    )
    from python.collect.level_session import (
        installed_levels,
        is_session_error,
        level_info_table,
        select_maps,
        session_text,
        skip_right_hand_drive_maps,
    )
    from python.debug.remote_status import status_dir as _status_dir

    status_root = _status_dir()
    try:
        bng = open_tech_beamngpy(
            host, port, home=cfg.get("home") or None, user=cfg.get("user") or None, launch=False,
        )
    except Exception as exc:
        if not is_session_error(exc):
            raise
        record_session_failure(status_root, session_text(exc))
        print(f"collect stop {session_text(exc)}", flush=True)
        run.stop("session_open_failed", session_text(exc))
        return 2
    widen_socket_timeout(bng, 120.0)
    writer = None
    ticks = TickLog(None)
    stepper = None
    if args.stepped:
        from python.collect.stepped import Stepper

        stepper = Stepper(bng, period_s=0.1, fps=args.step_fps, max_reads=args.stepped_max_reads, gap_s=args.stepped_gap_s)
        run.pin["stepped"] = stepper.meta
        print(f"collect stepped {json.dumps(stepper.meta, sort_keys=True)}", flush=True)
    try:
        skipped_levels: list[str] = []
        if map_names:
            installed, list_note = installed_levels(bng)
            if installed is None:
                print(f"collect level list unavailable ({list_note}); trying the requested maps", flush=True)
            else:
                kept, skipped_levels = select_maps(map_names, installed)
                for name in skipped_levels:
                    print(f"collect skip level {name} (not in this Tech install)", flush=True)
                map_names = tuple(kept)
            kept_drive, left_hand = skip_right_hand_drive_maps(map_names, level_info_table(bng))
            for name in left_hand:
                print(f"collect skip level {name} (roadRules.rightHandDrive)", flush=True)
                skipped_levels.append(name)
            map_names = tuple(kept_drive)
            if not map_names and not args.list_levels:
                if left_hand:
                    message = "requested maps are roadRules.rightHandDrive (left-hand traffic)"
                else:
                    message = "none of the requested maps are in this Tech install"
                record_session_failure(status_root, message)
                print(f"collect stop {message}", flush=True)
                run.stop("no_maps", message)
                return 2
        elif args.reload_level:
            print(f"collect reload level={args.reload_level}", flush=True)
        if args.list_levels or args.dump_roads or args.check_maps:
            run.tool = True
        if args.list_levels:
            return list_installed_levels(bng)
        if args.dump_roads:
            code = run_road_dumps(bng, map_names, cam_cfg, skipped_levels)
            if code != 0:
                record_session_failure(status_root, "dump-roads failed")
            return code
        if args.check_maps:
            code = run_map_checks(bng, map_names, cam_cfg, skipped_levels)
            if code != 0:
                record_session_failure(status_root, "check-maps failed")
            return code
        # A map rotation enters the level on the first segment, after the
        # writer exists. A single-level run keeps the scenario already started.
        vehicle = None
        roads: list[Any] = []
        painted = PaintedLanes([])
        heights_logged: set[str] = set()  # road_heights_line: once per map
        cams: dict[str, Any] = {}
        spawn_pos: tuple[float, float, float] | None = None
        # Bumped on every spawn, respawn, and level load; veh_meta is keyed on it.
        spawn_seq = 0
        # Only a level load spawns the ego car; a single-level run without
        # --reload-level drives whatever car is already there.
        ego_spawned = bool(map_names) or bool(args.reload_level)
        rig_warned: set[str] = set()
        segment_defer = BoundaryDefer("segment")
        segment_carry = CarryOver()
        respawn_defer = BoundaryDefer("respawn")
        # spawn_mark of a due respawn the hold already released once; a failed placement then
        # retries without re-arming the hold (and its log) every cap.
        respawn_released_for: float | None = None
        if not map_names:
            opened = enter_map(bng, str(args.reload_level or ""), cam_cfg, {})
            vehicle, roads, cams, err = opened.vehicle, opened.roads, opened.cameras, opened.error
            painted = painted_for(str(args.reload_level or ""))
            _log_road_heights(str(args.reload_level or ""), roads, heights_logged)
            if err or vehicle is None or not roads:
                message = err or "no vehicle after load"
                record_session_failure(status_root, message)
                print(f"collect stop {message}", flush=True)
                run.stop("level_load_failed", message)
                return 2
            if opened.spawn is not None:
                spawn_pos = (float(opened.spawn[0]), float(opened.spawn[1]), float(opened.spawn[2]))
            spawn_seq += 1
        writer = RawWriteQueue(
            RawFrameWriter(
                out,
                camera_sidecar(cam_cfg, rig_model=camera_rig, overrides=camera_overrides, chase=bool(args.chase_cam)),
            )
        )
        sem_classes_written = False
        ticks = TickLog(out / TICKS_FILE, 0.1)
        from python.data.strip_writer import STRIP_ORDER
        from python.debug.remote_status import CollectMeter, status_dir, write_collect_status

        meter = CollectMeter(STRIP_ORDER)
        status_root = status_dir()
        seed_bytes = directory_bytes(out)
        last_print = time.monotonic()
        last_disk = last_print
        from python.collect.excursion import (
            ABORT_AGGRESSION,
            ACTIVE,
            AI_DEFAULT_AGGRESSION,
            Excursion,
            ExcursionClock,
            WEAVE_STATS_NOTES,
            WeaveStats,
            build_sent_line,
            excursion_commands,
            gate_reason,
            near_junction,
            overspeed,
            plan_speed,
            ramp_heading_reached,
            targets_for,
        )

        import random

        # The spawn deck builds its own Random(0). This generator is only for
        # cruise gaps, so a non-zero --excursion-seed does not reshuffle spawns.
        gap_persist = bool(args.excursion_gap_set)
        excursion_rng = random.Random(int(args.excursion_seed))

        def new_clock() -> ExcursionClock:
            return ExcursionClock(
                gap_min_s=float(args.excursion_gap_min_s),
                gap_max_s=float(args.excursion_gap_max_s),
                rng=excursion_rng,
            )

        clock = new_clock()
        from python.collect.liveness import (
            ImpactWatch,
            LEVEL_SETTLE_HOLD_S,
            LEVEL_SETTLE_MIN_HZ,
            LEVEL_SETTLE_TIMEOUT_S,
            Liveness,
            SETTLE_S,
            SettleWindow,
            TELEPORT_RATE_HOLD_S,
            TELEPORT_SETTLE_MAX_S,
            TELEPORT_SETTLE_S,
            TIP_DIR_Z_LIVE,
            YieldGuard,
            car_is_driving,
            wait_for_stable_rate,
        )
        from python.collect.excursion import JUNCTION_AHEAD_M, fork_ahead_m

        live = Liveness()
        impact = ImpactWatch()
        settle = SettleWindow()
        yield_guard = YieldGuard(float(getattr(args, "min_live_yield", 0.0) or 0.0))
        last_row_i: int | None = None
        line_left_m: float | None = None
        spawn_cov: float | None = None
        spawn_road: str | None = None
        damage_seen = False
        damage_warned = False
        row_base = getattr(getattr(writer, "writer", None), "_n", None)
        weave_paint_min = float(args.min_paint_cov) if float(args.min_paint_cov) > 0.0 else WEAVE_GUARD_PAINT
        segment_aborts = 0
        recover_lost_s = 0.0
        schedule_cut = 0.0
        cut_at_load = 0.0
        last_end_done = -1.0
        stuck_ends = 0
        no_progress_max = max(0, int(getattr(args, "no_progress_ends", 0) or 0))
        segment_fail_maps: dict[str, set[str]] = {}
        cams_ready = False
        segment_open = False
        follow = RoadFollow()
        # The labeled ego lane: the painted pair the car is in, kept with
        # hysteresis from tick to tick. A respawn, a recover or a new segment
        # starts it fresh (the car is somewhere else).
        lane_track = LaneTracker()
        label_hit = None
        mark_recover = False
        gate_note = ""
        gate_log_t = 0.0
        warmup_since: float | None = None
        last_ai: tuple[Any, ...] | None = None
        held_tag: Excursion | None = None
        # Wall time t of the first tick of the current abort phase. An impact
        # inside an abort names it (abort_t0) so the whole abort is masked.
        abort_t0: float | None = None
        # Ego half width from the bbox (or etk800), read at each level load.
        ego_half_w: float | None = None
        ego_width: dict[str, Any] = {}
        width_for: Any = None
        # Seconds the painted lane at the car has been missing during a weave.
        paint_lost_s = 0.0
        PAINT_LOST_S = 0.5
        # A route run keeps the car on its route: a deck respawn would teleport it off the route.
        impact_respawn_on = not bool(getattr(args, "no_impact_respawn", False)) and route_driver is None
        impact_respawn_due = False
        impact_respawns: dict[str, int] = {"impacts": 0, "deck": 0, "recover": 0, "abort_same_tick": 0}
        loaded_map = ""
        loaded_index = -1
        speed_span = [speeds]
        # Effective speed range per segment (collect.json speed_ranges) and the
        # weave / lane change / recover counters (collect.json weave_stats).
        speed_ranges: dict[str, list[dict[str, Any]]] = {}
        weave_stats = WeaveStats()
        # Planning speed and phase of the move in progress (None between moves).
        plan_v: float | None = None
        plan_phase = ""
        plan_overspeed_noted = False
        # The lane change in progress: road covered since its line was sent,
        # against the planned ramp (None between lane changes).
        lane_change_run: dict[str, float] | None = None
        spawn_deck = None
        spawn_deck_map = ""
        spawn_kind = ""
        spawn_mark = -1.0e9
        respawn_s = max(0.0, float(args.respawn_min)) * 60.0
        recheck_min = max(0.0, float(getattr(args, "recheck_cov_min", 0.0) or 0.0))
        recheck_s = recheck_min * 60.0
        recheck_mark = 0.0
        stall_respawn_s = 0.0 if route_driver is not None else max(0.0, float(getattr(args, "stall_respawn_s", 0.0) or 0.0))
        # Loop seconds since the last spawn, recover or level load (the
        # driving clock stops while the car stands, so settle cannot be used).
        since_spawn = [0.0]
        deck_exhausted: dict[str, Any] = {}
        # Stall respawns in a row with no recorded row, and done_s at the last one.
        stall_streak: list[float] = [0, -1.0]
        tick_dt = 0.1
        stepped_prev_sig: dict[str, str] = {}
        # Phase-scheduled capture (raw_frames.CameraSchedule). Reset on
        # respawn and level load; the first tick after is the new anchor.
        cam_sched = CameraSchedule(cam_rates)
        # Training-only depth/sem drop to every other frame per camera while the
        # loop runs behind the 10 Hz plan; colour frames are never thinned.
        gt_gate = TrainGtGate(1.0 / COLLECT_HZ, thin=str(getattr(args, "gt_thin", "auto")) != "off")
        gt_prev_mono: list[float | None] = [None]

        def _flush_failed() -> bool:
            """Flush the background writer on exit; a lost or failed tick stops the run loudly."""
            report = writer.close() if writer is not None else {"ok": True}
            if isinstance(report, dict) and not report.get("ok", True):
                message = (
                    f"flush on exit: written={report.get('written')}/{report.get('enqueued')} "
                    f"failed={report.get('failed')} unflushed={report.get('unflushed')} error={report.get('error')}"
                )
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                print(f"collect stop writer_failed {message}", flush=True)
                run.stop("writer_failed", message)
                return True
            return False

        def _reset_gt_gate() -> None:
            # A level load, teleport or camera warm-up is a gap, not loop lag: the
            # first interval after it must not halve GT (TrainGtGate.reset).
            gt_gate.reset()
            gt_prev_mono[0] = None
        prev_dir: list[float] | None = None
        prev_dir_t: float | None = None
        last_error = ""
        cam_reasons: dict[str, str] = {}
        if vehicle is not None:
            for command in environment_commands(args.time_of_day, args.weather):
                try:
                    _queue(vehicle, command)
                except Exception as exc:
                    last_error = session_text(exc) if is_session_error(exc) else f"{type(exc).__name__}: {exc}"

        def _used_bytes() -> int:
            extra = 0
            try:
                extra = int(writer.stats().get("bytes_written") or 0)
            except Exception:
                extra = 0
            return int(seed_bytes) + extra

        def _publish(free: int | None, speed_now: float, route: str | None) -> None:
            payload = meter.snapshot(
                elapsed_s=done_s,
                disk_bytes=_used_bytes(),
                free_bytes=free,
                ai_speed_mps=speed_now,
                ai_mode=("manual" if route else "span"),
                ai_waypoint=route,
                out=str(out),
                target_s=target_s,
            )
            payload["raw_png_gb_per_hour"] = float(ceiling_gb)
            payload["raw_uncompressed_gb_per_hour"] = float(totals["uncompressed_gb_per_hour"])
            payload.update(writer.stats())
            payload["driver"] = "beamng_ai"
            payload["automatic"] = True
            payload["error"] = last_error
            payload["cam_drop_reason"] = dict(cam_reasons)
            payload["until_disk"] = bool(until_disk)
            payload.update(run.pin)
            if spawn_deck is not None:
                payload["spawn_mix"] = spawn_deck.summary()
                payload["road_repeats"] = spawn_deck.road_repeats()
                payload["spawn_types"] = spawn_deck.type_summary()
            if deck_exhausted:
                payload["deck_exhausted"] = dict(deck_exhausted)
            if yield_guard.enabled:
                payload["live_yield"] = yield_guard.summary()
            if target_s == float("inf"):
                payload["target_s"] = None
            write_collect_status(status_root, payload)

        def _tick_sleep(mark: float) -> None:
            """Sleep the rest of the 0.1 s period and log how long the sleep took (--stepped: step the sim)."""
            if _MARKS.on:
                _MARKS.mark("pre_sleep")
                ticks.note(**_MARKS.fields())
            began = time.perf_counter()
            if stepper is not None:
                stepper.step()
            else:
                time.sleep(tick_sleep_s(began - mark, 0.1))
            done = time.perf_counter()
            ticks.add("sleep_s", done - began)
            ticks.end(done)
            _MARKS.skip()

        def _tick_elapsed(mark: float) -> float:
            """Seconds this tick covered: wall time, or the stepped sim period."""
            return stepper.period_s if stepper is not None else max(1e-3, time.perf_counter() - mark)

        def _hz() -> float:
            try:
                written = int(writer.stats().get("written") or 0)
            except Exception:
                written = 0
            return achieved_hz(written if written > 0 else meter.frames, done_s)

        _publish(None, speed_at(done_s, speeds), waypoint_at(done_s, names))
        if status_root is not None:
            print(f"collect status={status_root / 'collect.json'}", flush=True)
        all_stale_since: float | None = None
        last_reason_line = ""
        smoke_ok = done_s > 0.0 or float(args.smoke_s) <= 0.0
        session_faults = 0

        last_probe_frames: dict[str, Any] = {}

        def _cam_rate_probe() -> bool:
            nonlocal session_faults, last_error, cam_reasons
            if not cams:
                return True
            try:
                frames, _stamps, cam_reasons = _poll_cameras(cams)
                session_faults = 0
            except Exception as exc:
                if not is_session_error(exc):
                    raise
                last_error = session_text(exc)
                _publish(None, speed, waypoint)
                _write_collect_crash(status_root, last_error, {})
                print(f"collect session {last_error}", flush=True)
                session_faults += 1
                return False
            last_probe_frames.clear()
            last_probe_frames.update(frames)
            return attached_frames_ready(cams, frames)

        def _wait_for_level_settle(label: str) -> int | None:
            nonlocal last_error
            if stepper is not None:
                stepper.release()  # the settle waits on a live frame rate
            if not cams:
                return None
            hold_s = LEVEL_SETTLE_HOLD_S if SETTLE_S > 0.0 else 0.0

            def _probe() -> bool:
                if session_faults >= 3:
                    return False
                return _cam_rate_probe()

            def _step(elapsed: float) -> float:
                if session_faults >= 3:
                    return 0.0
                return float(tick_sleep_s(elapsed, 0.1) or 0.0)

            ok, elapsed_s, hz, _t0, polls, ready_ever = wait_for_stable_rate(
                _probe,
                now=time.monotonic,
                sleep=time.sleep,
                step_sleep=_step,
                min_hz=LEVEL_SETTLE_MIN_HZ,
                hold_s=hold_s,
                timeout_s=LEVEL_SETTLE_TIMEOUT_S,
                cam_ready_timeout_s=ALL_CAM_STALE_S,
            )
            if session_faults >= 3:
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                run.stop("session_faults", f"3 camera polls in a row failed: {last_error}")
                return 2
            if ok:
                print(
                    f"collect level_settle {label} elapsed={elapsed_s:.2f}s hz={hz:.2f} polls={polls}",
                    flush=True,
                )
                return None
            if not ready_ever:
                waiting = ", ".join(cid for cid in cams if cid not in last_probe_frames) or "none"
                message = f"cameras did not all render within {ALL_CAM_STALE_S:.0f}s ({waiting})"
                last_error = message
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                _publish(None, speed, waypoint)
                _write_collect_crash(status_root, message, {})
                print(f"collect stop reason=camera_warmup {message}", flush=True)
                run.stop("camera_warmup", message)
                return 4
            message = (
                f"{label} frame rate did not settle ({hz:.2f} Hz < {LEVEL_SETTLE_MIN_HZ:.1f} Hz "
                f"after {elapsed_s:.1f}s)"
            )
            last_error = message
            _save_progress(done_s, done_s if target_s == float("inf") else target_s)
            _publish(None, speed, waypoint)
            _write_collect_crash(status_root, message, {})
            print(f"collect stop reason=level_settle_timeout {message}", flush=True)
            run.stop("level_settle_timeout", message)
            return 4

        def _settle_after_teleport(source: str) -> tuple[float, float, float]:
            nonlocal impact_respawn_due
            if stepper is not None:
                stepper.release()
            impact_respawn_due = False
            min_wait = TELEPORT_SETTLE_S if SETTLE_S > 0.0 else 0.0
            hold_s = TELEPORT_RATE_HOLD_S if SETTLE_S > 0.0 else 0.0
            if not cams:
                t0 = float(time.monotonic())
                if min_wait > 0.0:
                    time.sleep(min_wait)
                t1 = float(time.monotonic())
                return t0, t1, 0.0
            ok, elapsed_s, hz, t0, polls, _ready = wait_for_stable_rate(
                _cam_rate_probe,
                now=time.monotonic,
                sleep=time.sleep,
                step_sleep=lambda elapsed: float(tick_sleep_s(elapsed, 0.1) or 0.0),
                min_hz=LEVEL_SETTLE_MIN_HZ,
                hold_s=hold_s,
                min_wait_s=min_wait,
                timeout_s=TELEPORT_SETTLE_MAX_S,
            )
            t1 = float(time.monotonic())
            print(
                f"collect teleport_settle {segment_id} source={source} wait={elapsed_s:.2f}s "
                f"hz={hz:.2f} polls={polls} settled={ok}",
                flush=True,
            )
            return t0, t1, hz

        if not map_names and args.reload_level and cams:
            settle_code = _wait_for_level_settle(str(args.reload_level))
            if settle_code is not None:
                return settle_code
            settle.start(done_s, source="level_load", segment=str(args.reload_level), wall_t=time.time())

        def _abort(reason: str) -> int | None:
            """Respawn once. A second hard abort ends the segment and continues."""
            nonlocal segment_aborts, last_error, clock, last_ai, held_tag, prev_dir, prev_dir_t, spawn_pos, spawn_seq
            nonlocal segment_open, follow, label_hit, mark_recover, done_s, recover_lost_s
            nonlocal schedule_cut, last_end_done, stuck_ends, loaded_index, spawn_mark, recheck_mark
            segment_aborts += 1
            if stepper is not None:
                stepper.release()  # a teleport runs on a live sim; the next tick's step() pauses again
            print(f"collect abort {reason} segment={segment_id}", flush=True)
            last_error = f"{segment_id} {reason}"
            stall_s = max(0.0, float(live.slow_s)) if reason in ("stationary", "impact") else 0.0
            end_segment = (segment_aborts >= 2 and reason in HARD_SEGMENT_REASONS) or reason == "wrong_deck"
            if not end_segment:
                from python.collect.level_session import place_vehicle, recover_points, snap_to_road

                here = None
                if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                    here = (float(pos[0]), float(pos[1]), float(pos[2]))
                placed = None
                for near in recover_points(here, spawn_pos):
                    try:
                        placed = snap_to_road(bng, near)
                    except Exception as exc:
                        # Session errors come back as None; anything else is a bad
                        # road read. Record why, then let it end the run.
                        run.stop("road_read_error", f"{type(exc).__name__}: {exc}")
                        raise
                    if placed is not None:
                        break
                if placed is None:
                    message = f"{segment_id} aborted: {reason}; no road pose to respawn"
                else:
                    moved, mrot = placed
                    shift = place_vehicle(bng, vehicle, moved, mrot)
                    if shift:
                        message = f"{segment_id} aborted: {reason}; respawn failed: {shift}"
                    else:
                        print(
                            f"collect recover {segment_id} ({moved[0]:.1f},{moved[1]:.1f},{moved[2]:.1f})",
                            flush=True,
                        )
                        wait_t0, wait_t1, settled_hz = _settle_after_teleport("recover")
                        if route_driver is not None and route_driver.active:
                            from python.collect.long_route import route_place_z_error, route_plan_z

                            plan_z = route_plan_z(
                                route_driver.route, float(moved[0]), float(moved[1]), route_driver.index
                            )
                            # Compare settled z to the route plan z, not the snap pose
                            # (snap and settle can both land on a stacked deck).
                            deck_err = route_place_z_error(
                                (moved[0], moved[1], plan_z), _settled_xyz(vehicle)
                            )
                            if deck_err:
                                # Do not start following or send set_line. End the
                                # segment so the next open is a route resume (the
                                # cap is consumed; never loop forever on this deck).
                                print(f"collect recover {segment_id} failed {deck_err}", flush=True)
                                last_error = f"{segment_id} aborted: {reason}; respawn failed: {deck_err}"
                                end_segment = True
                        if not end_segment:
                            recover_lost_s += stall_s + max(0.0, wait_t1 - wait_t0)
                            live.reset()
                            clock = place_excursion_clock(clock, persist=gap_persist, fresh=new_clock)
                            last_ai = None
                            held_tag = None
                            prev_dir = None
                            prev_dir_t = None
                            follow = RoadFollow()
                            lane_track.reset()
                            label_hit = None
                            segment_open = False
                            spawn_pos = moved
                            spawn_mark = done_s
                            recheck_mark = done_s
                            spawn_seq += 1
                            _reset_gt_gate()
                            mark_recover = True
                            impact.reset()
                            yield_guard.reset()
                            settle.start(done_s)
                            settle.note_meta(
                                source="recover",
                                segment=segment_id,
                                wall_t=time.time(),
                                wait_t0=wait_t0,
                                wait_t1=wait_t1,
                                settled_hz=settled_hz,
                            )
                            since_spawn[0] = 0.0
                            return None
                if not end_segment:
                    last_error = message
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    _write_collect_crash(status_root, last_error, {})
                    print(f"collect stop {message}", flush=True)
                    run.stop("recover_failed", message)
                    return 2
            if end_segment:
                recover_lost_s += stall_s
                action, schedule_cut, _skipped = continue_after_segment_end(
                    done_s,
                    schedule_cut,
                    recover_lost_s,
                    reason,
                    map_name or segment_id,
                    segment_fail_maps,
                    map_names,
                    segment_s,
                    map_weights or None,
                    target_s,
                )
                print(f"collect segment end {segment_id} {reason}", flush=True)
                if action == "exit":
                    n_maps = len(segment_fail_maps.get(reason, ()))
                    if n_maps >= SEGMENT_FAIL_MAPS:
                        message = f"{reason} on {n_maps} maps"
                    else:
                        planned = target_s if target_s < float("inf") else 1.0
                        share = recover_lost_s / planned
                        message = f"recover lost {share:.0%} of the plan"
                    last_error = f"{segment_id} {message}"
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    _write_collect_crash(status_root, last_error, {})
                    print(f"collect stop {last_error}", flush=True)
                    run.stop("segment_fail", message)
                    return 2
                # A segment end never ends the run. rec3 (6a07d65) stopped here
                # with exit 0: segment #11 never drove, so done_s still equalled
                # #10's end and the old guard returned "ended".
                no_progress = last_end_done >= 0.0 and done_s <= last_end_done + 1e-3
                stuck_ends = stuck_ends + 1 if no_progress else 0
                if no_progress:
                    print(
                        f"collect segment end {segment_id} {reason}: no recorded row since the last segment end "
                        f"(done_s={done_s:.1f}, {stuck_ends} in a row); moving to the next segment",
                        flush=True,
                    )
                    if no_progress_max > 0 and stuck_ends >= no_progress_max:
                        message = f"{stuck_ends} segment ends in a row with no recorded row (last {segment_id} {reason})"
                        last_error = message
                        _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                        _publish(None, speed, waypoint)
                        _write_collect_crash(status_root, message, {})
                        run.stop("no_progress", message)
                        return STOP_EXIT_EARLY
                if action == "stop":
                    print(
                        f"collect schedule used up at done_s={done_s:.1f} < target; wrapping the map rotation "
                        f"(cut {schedule_cut:.0f}s -> 0)",
                        flush=True,
                    )
                    schedule_cut = 0.0
                    segment_carry.forgive()
                    loaded_index = -1  # reload: a fresh level and spawn, not the stuck pose
                last_end_done = done_s
                segment_aborts = 0
                segment_open = False
                return None

        def _speed_range(kind: str, kind_range: tuple[float, float], default_src: str) -> tuple[float, ...]:
            """Clamp a range to the flags, log it, record it for this segment, and return its speed cycle."""
            (lo, hi), src, empty = clamp_speed_range(kind_range, args.speed_min, args.speed_max)
            if src == "spawn_type":
                src = default_src
            if empty:
                print(f"collect speed_clamp kind={kind} range={kind_range[0]:.0f}-{kind_range[1]:.0f} "
                      f"flags={args.speed_min}-{args.speed_max} -> {lo:g}-{hi:g} (no overlap: flag range)", flush=True)
            print(f"collect speed_range seg={segment_id} kind={kind} range={lo:g}-{hi:g} src={src}", flush=True)
            entry = {"kind": kind, "range": [lo, hi], "src": src, "done_s": round(float(done_s), 3)}
            rows = speed_ranges.setdefault(segment_id, [])
            if not rows or {k: v for k, v in rows[-1].items() if k != "done_s"} != {
                k: v for k, v in entry.items() if k != "done_s"
            }:
                rows.append(entry)
            return speeds_for(lo, hi)

        def _apply_spawn(force: bool, source: str = "spawn") -> str | None:
            """Teleport to the next unused legal, on-road stratified spawn.

            Works on every map that has a road dump. Returns an error string
            when the map has no dump, the deck cannot load, or a forced first
            spawn finds no legal pose on the correct side of the road. Never
            silently keeps the level's fixed spawn or skips traffic.
            """
            nonlocal spawn_deck, spawn_deck_map, spawn_kind, spawn_mark, spawn_pos, spawn_seq, last_ai, segment_open, speed, spawn_cov
            nonlocal spawn_road, recheck_mark
            if vehicle is None:
                return None
            if not force and (respawn_s <= 0.0 or done_s - spawn_mark < respawn_s):
                return None
            if stepper is not None:
                stepper.release()  # the teleport and its settle run on a live sim
            if spawn_deck is not None and spawn_deck_map != map_name:
                spawn_deck = None
                spawn_deck_map = ""
            if spawn_deck is None:
                from python.collect.spawn_mix import SpawnDeck

                dump = spawn_roads_path(map_name)
                if dump is None:
                    return f"{map_name}: no road dump for a legal seeded spawn"
                load_t0 = time.perf_counter()
                cov_min = max(0.0, float(args.min_paint_cov))
                import random as _random

                try:
                    spawn_deck = SpawnDeck.load(
                        dump,
                        None if args.spawn_seed is None else _random.Random(int(args.spawn_seed)),
                        only_kind=args.spawn_kind,
                        painted=painted if cov_min > 0.0 and painted else None,
                        min_paint_cov=cov_min,
                        log=lambda text: print(f"collect {text}", flush=True),
                    )
                except Exception as exc:
                    spawn_deck = None
                    spawn_deck_map = ""
                    return f"{map_name}: spawn deck failed to load: {type(exc).__name__}: {exc}"
                spawn_deck_map = map_name
                print(
                    f"collect spawn deck paint filter "
                    f"{'min_cov=' + format(cov_min, '.2f') if spawn_deck.filtering() else 'off'} "
                    f"load_ms={(time.perf_counter() - load_t0) * 1000.0:.0f}",
                    flush=True,
                )
                try:
                    prior = json.loads(progress_path.read_text(encoding="utf-8")).get("road_repeats")
                except Exception:
                    prior = None
                seeded = spawn_deck.seed_repeats(prior)
                if seeded:
                    skipped_n = spawn_deck.skip_recorded(prior)
                    print(
                        f"collect spawn repeats resumed roads={seeded} from {progress_path.name}; "
                        f"skipping {skipped_n} already-picked roads",
                        flush=True,
                    )
                if recheck_s > 0.0:
                    print(
                        f"collect recheck_cov every {recheck_min:g} min "
                        f"{'on' if spawn_deck.filtering() else 'off (needs --min-paint-cov > 0 and painted lanes)'}",
                        flush=True,
                    )
            if spawn_deck.exhausted:
                if spawn_deck.summary()["picks"] == 0:
                    return f"{map_name}: no legal on-road spawn (correct side of the road)"
                return None
            if route_driver is not None and route_driver.active and route_driver.spawns > 0:
                if source != "segment":
                    return None  # timed, stall, impact, recheck or low-yield: a deck road would put the car far off the route
                # The segment ended (the car stopped and a recover did not move it) with the route still being driven. The
                # deck would draw a road anywhere on the map: the smoke put the car 2 km off the route and the driver never
                # got it back. Respawn on the route itself, a nudge past where it got to, or end the clip.
                picked, why = route_driver.resume()
                if picked is None:
                    return f"{map_name}: route respawn impossible: {why}"
                print(
                    f"collect route resume {segment_id} s={route_driver.progress_m:.0f}m of {route_driver.route.total_m:.0f}m "
                    f"nudge={route_driver.skipped_m / max(1, route_driver.resumes):.0f}m resumes={route_driver.resumes} "
                    f"kind={picked.kind}",
                    flush=True,
                )
            elif route_driver is not None and route_driver.active and route_driver.state == "idle" and route_driver.lines_sent == 0:
                # The route's own start (a highway end, facing along it), not a deck draw.
                from python.collect.long_route import route_spawn_pick

                picked = route_spawn_pick(route_driver.route)
                route_driver.note_start()
                print(
                    f"collect route start {segment_id} road={route_driver.route.start_road} "
                    f"direction={route_driver.route.direction} highway={route_driver.route.highway_m:.0f}m "
                    f"return={route_driver.route.return_m:.0f}m",
                    flush=True,
                )
            else:
                picked = spawn_deck.take(source)
            if picked is None:
                mix = spawn_deck.summary()
                deck_exhausted.update(
                    {
                        "exhausted": True,
                        "segment": segment_id,
                        "source": source,
                        "done_s": round(float(done_s), 3),
                        "picks": mix["picks"],
                        "used": mix["used"],
                        "roads": mix["roads"],
                        "spawn_road": spawn_road,
                    }
                )
                print(
                    f"collect deck exhausted {segment_id} source={source} picks={mix['picks']} "
                    f"used={mix['used']}/{mix['roads']} roads; keeping the current spawn "
                    f"road={spawn_road or 'na'} (no respawn)",
                    flush=True,
                )
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                if mix["picks"] == 0:
                    return f"{map_name}: no legal on-road spawn (correct side of the road)"
                return None
            from python.collect.level_session import place_vehicle
            from python.collect.spawn_mix import queue_companion_traffic

            shift = place_vehicle(bng, vehicle, picked.pos, picked.rot)
            if shift:
                print(f"collect spawn {segment_id} {picked.kind} failed {shift}", flush=True)
                # "segment" is a route resume: resume() already advanced the driver, so swallowing
                # this would burn a resume and keep driving from the stall. "recheck" callers also
                # honour the error return; stall/impact mid-run still keep the current pose.
                return failed_route_place_message(source, map_name, shift)
            count = traffic_count(args.traffic, map_name)
            ge = getattr(bng, "queue_lua_command", None)
            slots, notes = [], []
            if count and spawn_deck is not None:
                slots, notes = spawn_deck.traffic_slots(
                    picked, count, float(args.traffic_ahead_m), float(args.traffic_behind_m)
                )
                for note in notes:
                    print(f"collect {note}", flush=True)
                placed = " ".join(f"{where}={along:.1f}m" for where, _p, _r, along in slots) or "none"
                print(
                    f"collect traffic {segment_id} placed {placed} "
                    f"(want ahead={float(args.traffic_ahead_m):.0f}m behind={float(args.traffic_behind_m):.0f}m along the road)",
                    flush=True,
                )
            queue_companion_traffic(ge, picked, count, slots)
            print(
                f"collect spawn {segment_id} {picked.kind} "
                f"({picked.pos[0]:.1f},{picked.pos[1]:.1f},{picked.pos[2]:.1f}) "
                f"speed={picked.speed[0]:.0f}-{picked.speed[1]:.0f} traffic={count} "
                f"paint_cov={'na' if picked.paint_cov is None else format(picked.paint_cov, '.2f')} "
                f"select_ms={spawn_deck.last_ms:.0f}",
                flush=True,
            )
            wait_t0, wait_t1, settled_hz = _settle_after_teleport(source)
            if route_driver is not None and route_driver.active:
                from python.collect.long_route import route_place_z_error, route_plan_z

                plan_z = route_plan_z(
                    route_driver.route, float(picked.pos[0]), float(picked.pos[1]), route_driver.index
                )
                deck_err = route_place_z_error(
                    (picked.pos[0], picked.pos[1], plan_z), _settled_xyz(vehicle)
                )
                if deck_err:
                    # Do not start following or send set_line. The existing
                    # spawn_failed / resume path handles the error (a resume
                    # already counted this attempt; never loop forever).
                    print(f"collect spawn {segment_id} {picked.kind} failed {deck_err}", flush=True)
                    return failed_route_place_message(source, map_name, deck_err)
            spawn_kind = picked.kind
            spawn_cov = picked.paint_cov
            spawn_road = str(picked.road_id)
            spawn_mark = done_s
            recheck_mark = done_s
            spawn_pos = picked.pos
            spawn_seq += 1
            prev_dir = None
            prev_dir_t = None
            _reset_gt_gate()
            lane_track.reset()
            impact.reset()
            yield_guard.reset()
            settle.start(done_s)
            settle.note_meta(
                source=source,
                segment=segment_id,
                wall_t=time.time(),
                wait_t0=wait_t0,
                wait_t1=wait_t1,
                settled_hz=settled_hz,
            )
            since_spawn[0] = 0.0
            speed_span[0] = _speed_range(picked.kind, (float(picked.speed[0]), float(picked.speed[1])), "spawn_type")
            speed = speed_at(done_s, tuple(speed_span[0]))
            last_ai = None
            live.reset()
            segment_open = False

        def _can_stall_respawn() -> bool:
            return (
                stall_respawn_s > 0.0
                and not (stall_streak[0] >= STALL_RESPAWN_STREAK and done_s <= stall_streak[1] + 1e-3)
                and vehicle is not None
                and spawn_deck is not None
                and not spawn_deck.exhausted
            )

        def _stall_respawn(t_now: float) -> bool:
            """Respawn a stalled car from the deck. False when no spawn was taken."""
            stalled = float(live.slow_s)
            kind_was, road_was = spawn_kind or None, spawn_road
            here = None if pos is None else [round(float(v), 2) for v in list(pos)[:3]]
            stall_streak[0] = stall_streak[0] + 1 if done_s <= stall_streak[1] + 1e-3 else 1
            stall_streak[1] = float(done_s)
            picks_before = spawn_deck.summary()["picks"]
            _apply_spawn(True, "stall")
            took = spawn_deck.summary()["picks"] > picks_before
            where = "na" if here is None else f"({here[0]:.1f},{here[1]:.1f},{here[2]:.1f})"
            print(
                f"collect stall_respawn {segment_id} {kind_was or '-'} stalled={stalled:.1f}s "
                f">= {stall_respawn_s:.0f}s pos={where} spawn_road={road_was or 'na'} -> "
                f"{('respawn road=' + str(spawn_road) + ' type=' + str(spawn_deck.last_type)) if took else 'keep (deck exhausted)'}",
                flush=True,
            )
            append_jsonl(
                out / CUTS_FILE,
                {
                    "kind": "stall",
                    "reason": "stall_respawn",
                    "t": round(float(t_now), 6),
                    "i": last_row_i,
                    "segment": segment_id,
                    "map": map_name or None,
                    "spawn_type": kind_was,
                    "spawn_road": road_was,
                    "pos": here,
                    "stalled_s": round(stalled, 2),
                    "stall_respawn_s": stall_respawn_s,
                    "action": "respawn" if took else "keep",
                    "new_spawn_road": spawn_road if took else None,
                    "new_road_type": spawn_deck.last_type if took else None,
                    "done_s": round(float(done_s), 3),
                },
            )
            return took

        def _impact_respawn(t_now: float) -> bool:
            """Respawn from the deck right after a logged impact. False when no spawn was taken."""
            here = None if pos is None else [round(float(v), 2) for v in list(pos)[:3]]
            kind_was, road_was = spawn_kind or None, spawn_road
            took = False
            if map_name == "west_coast_usa" and vehicle is not None and spawn_deck is not None and not spawn_deck.exhausted:
                picks_before = spawn_deck.summary()["picks"]
                _apply_spawn(True, "impact")
                took = spawn_deck.summary()["picks"] > picks_before
            impact_respawns["deck" if took else "recover"] += 1
            where = "na" if here is None else f"({here[0]:.1f},{here[1]:.1f},{here[2]:.1f})"
            print(
                f"collect impact_respawn {segment_id} n={impact_respawns['deck'] + impact_respawns['recover']} "
                f"pos={where} spawn_road={road_was or 'na'} -> "
                f"{('respawn road=' + str(spawn_road) + ' type=' + str(spawn_deck.last_type)) if took else 'recover in place'}",
                flush=True,
            )
            append_jsonl(
                out / CUTS_FILE,
                {
                    "kind": "impact",
                    "reason": "impact_respawn",
                    "t": round(float(t_now), 6),
                    "i": last_row_i,
                    "segment": segment_id,
                    "map": map_name or None,
                    "spawn_type": kind_was,
                    "spawn_road": road_was,
                    "pos": here,
                    "action": "respawn" if took else "recover",
                    "new_spawn_road": spawn_road if took else None,
                    "done_s": round(float(done_s), 3),
                },
            )
            _save_progress(done_s, done_s if target_s == float("inf") else target_s)
            return took

        def _spawn_extra() -> dict[str, Any] | None:
            extra: dict[str, Any] = dict(run.pin)
            if spawn_deck is not None:
                extra["spawn_mix"] = spawn_deck.summary()
                extra["road_repeats"] = spawn_deck.road_repeats()
                extra["spawn_types"] = spawn_deck.type_summary()
            if deck_exhausted:
                extra["deck_exhausted"] = dict(deck_exhausted)
            if yield_guard.enabled:
                extra["live_yield"] = yield_guard.summary()
            extra["impact_respawn"] = {"on": impact_respawn_on, **impact_respawns}
            if route_driver is not None:
                extra["route_driver"] = route_driver.summary()
            windows = settle.summary()
            if windows:
                extra["settle_windows"] = windows
            extra["speed_ranges"] = {k: list(v) for k, v in speed_ranges.items()}
            extra["weave_stats"] = weave_stats.summary()
            # Held segment-switch seconds carried over, and how many are not yet repaid.
            extra["segment_carry"] = segment_carry.summary()
            # Cruise puts the AI aggression back after an abort (scripts/abort_aggression_tag.py reads this).
            extra["ai_aggression"] = {"abort": ABORT_AGGRESSION, "reset_to": AI_DEFAULT_AGGRESSION, "reset_on": "cruise"}
            # Lane-change rows carry the peak heading reached so far (older recordings: the full-ramp peak).
            extra["lane_change_tag"] = "peak_so_far"
            extra["notes"] = {
                "weave_stats": dict(WEAVE_STATS_NOTES),
                "lane_change_tag": "peak_so_far: a lane-change row's target_heading_rad is the peak heading the sent "
                                   "line has reached so far; older recordings used the full-ramp peak",
            }
            if ego_width:
                extra["ego_width"] = dict(ego_width)
            from python.collect.level_session import ego_paint

            extra["ego"] = {"model": ego["model"], "part_config": ego["part_config"],
                            "camera_rig_model": camera_rig, "camera_overrides": camera_overrides,
                            "spawned": ego_spawned,
                            "paint": ego_paint() if ego_spawned else None}
            return extra or None

        def _save_progress(done: float, target: float) -> None:
            save_progress(progress_path, done, target, _spawn_extra())
            if route_driver is not None:
                from python.collect.long_route import write_driver_summary

                write_driver_summary(out, route_driver)

        def _say_repeats() -> None:
            if spawn_deck is not None:
                for line in spawn_deck.repeat_lines() + spawn_deck.type_lines():
                    print(f"collect {line}", flush=True)
                if deck_exhausted:
                    print(
                        f"collect deck exhausted at {deck_exhausted['done_s']:.0f}s ({deck_exhausted['segment']}, "
                        f"{deck_exhausted['used']}/{deck_exhausted['roads']} roads used)",
                        flush=True,
                    )

        def _impact_end(how: str, t_end: float) -> None:
            """Close an open impact in the sidecar so the trainer knows where the mask ends."""
            if not impact.open:
                return
            append_jsonl(
                out / IMPACTS_FILE,
                {
                    "kind": "impact_end",
                    "t": round(float(t_end), 6),
                    "how": str(how),
                    "segment": segment_id,
                    "since_impact_s": round(float(impact.since_impact or 0.0), 3),
                },
            )
            impact.close()

        # Control-input fields (python/collect/control_log.py): probe count, last traffic
        # read, the spawn_seq veh_meta was sent for, and the AI commands sent so far.
        from python.collect.recorder_v4 import append_signal_tick, with_brake_lights

        ctl_ticks = 0
        ctl_traffic_at: float | None = None
        bngpy_version = _beamngpy_version()
        ctl_pipelined = _beamngpy_pipeline_ok(bngpy_version)
        if not ctl_pipelined:
            print(f"collect ctl pipeline off: beamngpy __version__={bngpy_version!r} is not 1.36.x; "
                  "probe and traffic reads use separate round-trips", flush=True)
        run.ctl_reads = {"pipelined": ctl_pipelined, "probes": 0, "probe_null": 0, "traffic_reads": 0, "traffic_null": 0}
        ctl_meta_for: int | None = None
        ai_cmd = control_log.ai_cmd_state()
        static_done: set[str] = set()

        def _capture_static(map_label: str) -> None:
            """One scenetree read per map. Off unless ``--static-signs``."""
            if not args.static_signs:
                return
            label = str(map_label or "").strip() or "loaded"
            if label in static_done:
                return
            static_done.add(label)
            from python.collect.static_signs import STATIC_SIGNS_NAME, record_static_signs

            try:
                record_static_signs(bng, label, out / STATIC_SIGNS_NAME)
            except Exception as exc:  # noqa: BLE001 — keep collecting; the marker is the record
                print(
                    f"[GVD] stop-sign source: absent on {label}: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        if args.static_signs and not map_names:
            _capture_static("")
        while done_s < target_s:
            run.beat(done_s)
            if stop_file(out).is_file():
                _save_progress(done_s, target_s if target_s < float("inf") else done_s)
                _publish(None, speed_at(done_s, speeds), waypoint_at(done_s, names))
                _say_repeats()
                print("collect stop requested", flush=True)
                if _flush_failed():
                    return 2
                run.stop("requested", f"stop file {stop_file(out)}")
                return 0
            elapsed = done_s
            # Pay carried hold time back to the schedule, evenly until target_s (both cuts move,
            # so this is not mistaken for an abort or yield cut).
            repaid = segment_carry.repay(done_s)
            schedule_cut += repaid
            cut_at_load += repaid
            speed = speed_at(elapsed, tuple(speed_span[0]))
            waypoint = waypoint_at(elapsed, names)
            map_name, seg_index = segment_at(
                elapsed + schedule_cut,
                map_names,
                segment_s,
                map_weights or None,
                None if target_s == float("inf") else target_s,
            )
            # A clock-driven chunk switch (no abort or yield cut since the load)
            # waits for cruise and the end of the settle window, at most 30 s.
            if (
                loaded_index >= 0
                and schedule_cut == cut_at_load
                and segment_changed(loaded_map, loaded_index, map_name, seg_index)
            ):
                was_held = segment_defer.pending()
                if segment_defer.hold(done_s, boundary_wait_reason(clock.phase, settle.active(done_s))):
                    map_name, seg_index = loaded_map, loaded_index
                elif was_held:
                    # Carry the wait over: the next chunk starts where the switch first fell
                    # due, not with what is left of its slot. CarryOver repays it evenly over
                    # the rest of the run, so it does not all come out of the last chunk.
                    # add() returns what fell due since repay(done_s) above: 0.0 here.
                    settled = segment_carry.add(segment_defer.waited_s, done_s, target_s)
                    schedule_cut += settled - segment_defer.waited_s
                    cut_at_load += settled
                    map_name, seg_index = segment_at(
                        elapsed + schedule_cut, map_names, segment_s, map_weights or None,
                        None if target_s == float("inf") else target_s,
                    )
                if was_held and seg_index > loaded_index + 1:
                    # The hold outlasted a short chunk: load the next chunk, not the one after it.
                    map_name, seg_index = segment_piece(
                        loaded_index + 1, map_names, segment_s, map_weights or None,
                        None if target_s == float("inf") else target_s,
                    )
            else:
                segment_defer.clear()
            segment_id = f"{map_name}#{seg_index}" if map_name else "current#0"
            run.segment = segment_id
            if not map_names and segment_id not in speed_ranges:
                # A single-level run has no segment load: record its range once here.
                speed_span[0] = _speed_range("level", (8.0, 17.0), "flag" if flags_set else "default")
                speed = speed_at(elapsed, tuple(speed_span[0]))
            if map_name == loaded_map and seg_index == loaded_index:
                respawn_due = (
                    map_name == "west_coast_usa" and vehicle is not None
                    and respawn_s > 0.0 and done_s - spawn_mark >= respawn_s
                    and not (spawn_deck is not None and spawn_deck.exhausted)
                )
                if not respawn_due:
                    respawn_defer.clear()
                held = (respawn_due and respawn_released_for != spawn_mark
                        and respawn_defer.hold(done_s, boundary_wait_reason(clock.phase, settle.active(done_s))))
                if not held:
                    mark_before = spawn_mark
                    _apply_spawn(False)
                    if respawn_due and spawn_mark == mark_before:
                        respawn_released_for = spawn_mark
            if segment_changed(loaded_map, loaded_index, map_name, seg_index):
                print(f"collect segment {segment_id}", flush=True)
                opened = None
                reloaded = False
                if stepper is not None:
                    stepper.release()
                if needs_level_reload(loaded_map, map_name):
                    # enter_map drops the live cameras before begin_level.
                    # A failed new-map load must not restore those already-dropped
                    # cams or keep collecting on the previous level.
                    last_load_error = ""
                    for attempt in range(1, LEVEL_LOAD_ATTEMPTS + 1):
                        opened = enter_map(bng, map_name, cam_cfg, cams)
                        vehicle, roads, cams, err = opened.vehicle, opened.roads, opened.cameras, opened.error
                        painted = painted_for(map_name)
                        _log_road_heights(map_name, roads, heights_logged)
                        if not (err or vehicle is None or not roads or not cams):
                            reloaded = True
                            break
                        last_load_error = err or "no vehicle after load"
                        if attempt < LEVEL_LOAD_ATTEMPTS:
                            print(
                                f"collect level load retry {attempt}/{LEVEL_LOAD_ATTEMPTS} "
                                f"{map_name}: {last_load_error}",
                                flush=True,
                            )
                    if not reloaded:
                        last_error = last_load_error
                        _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                        _publish(None, speed, waypoint)
                        _write_collect_crash(status_root, last_error, {})
                        print(f"collect stop {last_error}", flush=True)
                        run.stop("level_load_failed", last_error)
                        return 2
                else:
                    print(f"collect segment {segment_id} same map; respawn without reload", flush=True)
                loaded_map = map_name
                loaded_index = seg_index
                if args.static_signs:
                    _capture_static(map_name)
                cut_at_load = schedule_cut
                last_ai = None
                held_tag = None
                clock = place_excursion_clock(clock, persist=gap_persist, fresh=new_clock)
                live.reset()
                segment_aborts = 0
                if reloaded:
                    cams_ready = False
                    settle_code = _wait_for_level_settle(segment_id)
                    if settle_code is not None:
                        return settle_code
                segment_open = False
                follow = RoadFollow()
                lane_track.reset()
                label_hit = None
                gate_note = ""
                warmup_since = None
                if opened is not None and opened.spawn is not None:
                    spawn_pos = (float(opened.spawn[0]), float(opened.spawn[1]), float(opened.spawn[2]))
                spawn_seq += 1
                prev_dir = None
                prev_dir_t = None
                cam_sched.reset()
                _reset_gt_gate()
                impact.reset()
                yield_guard.reset()
                settle.start(done_s)
                settle.note_meta(source="segment", segment=segment_id, wall_t=time.time())
                since_spawn[0] = 0.0
                line_left_m = None
                if vary_env:
                    tod, sky = segment_env(seg_index)
                    sky_commands = environment_commands(tod, sky)
                else:
                    sky_commands = environment_commands(args.time_of_day, args.weather)
                # A new level starts on the off-deck range; a deck spawn below replaces it.
                speed_span[0] = _speed_range("level", (8.0, 17.0), "flag" if flags_set else "default")
                speed = speed_at(done_s, tuple(speed_span[0]))
                # Only a same-map open of the next segment, while a route is already started, is a
                # route resume (source "segment"). The first open, and every non-route open, stay
                # source "spawn" so the deck's type mix is unchanged.
                spawn_src = (
                    "segment"
                    if route_driver is not None and route_driver.active and route_driver.spawns > 0
                    else "spawn"
                )
                spawn_err = _apply_spawn(True, spawn_src)
                if spawn_err:
                    last_error = spawn_err
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    _write_collect_crash(status_root, last_error, {})
                    print(f"collect stop {last_error}", flush=True)
                    run.stop("spawn_failed", last_error)
                    return 2
                for command in sky_commands:
                    try:
                        _queue(vehicle, command)
                    except Exception as exc:
                        last_error = session_text(exc) if is_session_error(exc) else f"{type(exc).__name__}: {exc}"
                        _write_collect_crash(status_root, last_error, {})
            if excursions_on and vehicle is not None and width_for is not vehicle:
                # Once per spawned vehicle (session open or level load).
                width_for = vehicle
                ego_half_w, width_note = vehicle_half_width(vehicle)
                ego_width = {"half_m": None if ego_half_w is None else round(float(ego_half_w), 3),
                             "note": width_note, "segment": segment_id}
                print(f"collect vehicle width {segment_id} {width_note}", flush=True)
                if ego_half_w is None:
                    last_error = f"vehicle width unknown: {width_note}"
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    _write_collect_crash(status_root, last_error, {})
                    print(f"collect stop {last_error}", flush=True)
                    run.stop("vehicle_width", width_note)
                    return 2
            if stepper is not None:
                stepper.engage()  # after the car settled; a no-op while already paused
            tick_mark = time.perf_counter()
            _tl_pc0 = time.perf_counter()
            ticks.start(tick_mark)
            _tl_pc1 = time.perf_counter()
            _MARKS.begin(tick_mark)
            try:
                if stepper is not None:
                    frames, stamps, cam_reasons, settle_info = settle_frames(
                        lambda: _poll_cameras(cams), stepper.sig, sleep=time.sleep, now=time.monotonic,
                        max_reads=stepper.max_reads, gap_s=stepper.gap_s,
                    )
                    stepper.note(settle_info)
                    stepper.mark_settled()
                else:
                    frames, stamps, cam_reasons = _poll_cameras(cams)
                ticks.add("poll_s", time.perf_counter() - tick_mark)
                _MARKS.skip()
                if _PROFILE_STAGES["on"] and _POLL_STAGES:
                    ticks.note(
                        fetch_s=_POLL_STAGES.get("fetch_s"),
                        decode_s=_POLL_STAGES.get("decode_s"),
                        sig_s=_POLL_STAGES.get("sig_s"),
                        gt_s=_POLL_STAGES.get("gt_s"),
                        fetch_sum_s=_POLL_STAGES.get("fetch_sum_s"),
                        decode_sum_s=_POLL_STAGES.get("decode_sum_s"),
                        sig_sum_s=_POLL_STAGES.get("sig_sum_s"),
                        gt_sum_s=_POLL_STAGES.get("gt_sum_s"),
                        cam_stages=_POLL_STAGES.get("per_cam"),
                    )
                if _MARKS.on:
                    ticks.note(ob_tlstart_s=round(_tl_pc1 - _tl_pc0, 6))  # TickLog.start (prev line json+write): inside poll_s
                _mk("poll_notes")
            except Exception as exc:
                if not is_session_error(exc):
                    raise
                last_error = session_text(exc)
                _publish(None, speed, waypoint)
                _write_collect_crash(status_root, last_error, {})
                print(f"collect session {last_error}", flush=True)
                session_faults += 1
                if session_faults >= 3:
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    run.stop("session_faults", f"3 camera polls in a row failed: {last_error}")
                    return 2
                time.sleep(0.5)
                continue
            session_faults = 0
            reason_line = ", ".join(f"{cid}={cam_reasons[cid]}" for cid in sorted(cam_reasons))
            if reason_line and reason_line != last_reason_line:
                print(f"collect cam drop {reason_line}", flush=True)
                last_reason_line = reason_line
            all_stale_since, outage = camera_outage(
                all_stale_since, time.monotonic(), bool(frames), cam_reasons,
            )
            if outage:
                last_error = outage
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                _publish(None, speed, waypoint)
                _write_collect_crash(status_root, outage, cam_reasons)
                print(f"collect stop {outage}", flush=True)
                run.stop("camera_outage", outage)
                return 4
            if stepper is not None:
                # --stepped tick order: step (end of last tick) -> settle cams -> THIS POLL BLOCK -> row.
                # Everything read per tick (vehicle state/pose below; the per-tick traffic read from
                # gvd/traffic-label-sync must be added in this block, after this guard) is read while still
                # paused after the settle, so it shares the cams' sim time. Its stamp is sample["sim_t"]
                # (State.time), the same value the row writes as ego.sim_t. No second clock.
                # Capture-worker hook (Redesigner, behind his flag): frames from latest(cid) enter here only
                # through capture_stamp.admit_captured (stale seq / >1 sim frame off -> recorded missing).
                stepper.require_settled("vehicle/traffic poll")
            _mk("pre_veh")
            veh_mark = time.monotonic()
            veh_pc0 = time.perf_counter()
            want_probe = ctl_ticks % int(args.ctl_probe_every) == 0
            ctl_ticks += 1
            want_traffic = ctl_traffic_at is None or veh_mark - ctl_traffic_at >= control_log.TRAFFIC_EVERY_S
            if want_traffic:
                ctl_traffic_at = veh_mark
            # The probe and the traffic read share the sensor poll's round-trip.
            ego_pc0 = time.perf_counter()
            sample, probe_reply, traffic_reply = _read_vehicle_ctl(
                vehicle,
                bng,
                control_log.VE_PROBE if want_probe else None,
                control_log.TRAFFIC_CHUNK if want_traffic else None,
                pipelined=ctl_pipelined,
            )
            ego_pc1 = time.perf_counter()
            if want_probe:
                run.ctl_reads["probes"] += 1
                run.ctl_reads["probe_null"] += probe_reply is None
            if want_traffic:
                run.ctl_reads["traffic_reads"] += 1
                run.ctl_reads["traffic_null"] += traffic_reply is None
            probe = control_log.parse_ve_probe(probe_reply) if want_probe else control_log.probe_nulls()
            traffic_now = None
            lights_pc0 = time.perf_counter()
            if want_traffic:
                try:
                    traffic_now = control_log.parse_traffic(traffic_reply)
                except Exception:
                    traffic_now = None
                lamp_pc0 = time.perf_counter()
                if traffic_now is not None:
                    try:
                        traffic_now = with_brake_lights(traffic_now, bng)
                    except Exception:
                        # The helper already masks. This only runs if it raises.
                        traffic_now = [
                            {**car, "brake_lights": None} if isinstance(car, dict) else car
                            for car in traffic_now
                        ]
            lights_pc1 = time.perf_counter()
            ticks.add("veh_s", lights_pc1 - veh_pc0)
            _MARKS.skip()
            _vs = dict(_VEH_SPANS)
            if _PROFILE_STAGES["on"]:
              ticks.note(
                veh_send_s=round(_vs.get("send_s", 0.0), 6),
                ego_read_s=round(_vs.get("ego_read_s", 0.0), 6),
                probe_reply_s=round(_vs.get("probe_reply_s", 0.0), 6),
                traffic_read_s=round(_vs.get("traffic_read_s", 0.0), 6),
                traffic_parse_s=round(lamp_pc0 - lights_pc0, 6) if want_traffic else 0.0,
                lamp_s=round(lights_pc1 - lamp_pc0, 6) if want_traffic else 0.0,
                n_traffic=len(traffic_now) if isinstance(traffic_now, list) else 0,
            )
            main_stamp = stamps.get("main") if isinstance(stamps, dict) else None
            sim_t = sample.get("sim_t")
            ticks.note(
                sim_t=sim_t,
                cam_t=main_stamp.get("sensor_t") if isinstance(main_stamp, dict) else None,
                veh_poll_s=round(ego_pc1 - ego_pc0, 6),
                lights_s=round(lights_pc1 - lights_pc0, 6) if want_traffic else 0.0,
                traffic_wanted=bool(want_traffic),
                probe_wanted=bool(want_probe),
            )
            hows = [s.get("cap_how") for s in (stamps or {}).values() if isinstance(s, dict)]
            ticks.note(
                n_sig_repeat=sum(1 for h in hows if h == "repeat"),
                n_sig_changed=sum(1 for h in hows if h == "changed"),
                n_sig_first=sum(1 for h in hows if h == "first"),
                n_cams_stamped=len(hows),
            )
            if stepper is not None:
                ticks.note(reads=max((e["reads"] for e in settle_info.values()), default=0),
                           settle_s=max((e["settle_s"] for e in settle_info.values()), default=0.0))
            _mk("veh_notes")
            pos = sample.get("pos")
            direction = sample.get("dir")
            now = time.time()
            # Same perf_counter clock as cams.<cid>.cap_lo/cap_hi (python/data/capture_stamp.py).
            tick_pc = round(time.perf_counter(), 6)
            if sample.get("yaw_rate") is None:
                sample["yaw_rate"] = yaw_rate_from_dirs(
                    prev_dir, direction, 0.0 if prev_dir_t is None else now - prev_dir_t,
                )
            if direction is not None:
                prev_dir = direction
                prev_dir_t = now
            dir_z = None
            if isinstance(direction, (list, tuple)) and len(direction) >= 3:
                try:
                    dir_z = float(direction[2])
                except (TypeError, ValueError):
                    dir_z = None
            up_vec = sample.get("up")
            up_z = None
            if isinstance(up_vec, (list, tuple)) and len(up_vec) >= 3:
                try:
                    up_z = float(up_vec[2])
                except (TypeError, ValueError):
                    up_z = None
            try:
                speed_mps_f = None if sample.get("speed_mps") is None else float(sample.get("speed_mps"))
            except (TypeError, ValueError):
                speed_mps_f = None
            # Every shaped move is planned at max(measured, target).
            v_plan, v_meas, v_src = plan_speed(speed_mps_f, speed)
            v_plan = speed if v_plan is None else v_plan
            try:
                damage_f = None if sample.get("damage") is None else float(sample.get("damage"))
            except (TypeError, ValueError):
                damage_f = None
            if not cams_ready:
                if attached_frames_ready(cams, frames):
                    cams_ready = True
                    warmup_since = None
                    _reset_gt_gate()
                    print(f"collect cameras live {sorted(cams)}", flush=True)
                else:
                    if warmup_since is None:
                        warmup_since = time.monotonic()
                    elif time.monotonic() - warmup_since > ALL_CAM_STALE_S:
                        waiting = ", ".join(cid for cid in cams if cid not in frames) or "none"
                        message = f"cameras did not all render within {ALL_CAM_STALE_S:.0f}s ({waiting})"
                        last_error = message
                        _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                        _publish(None, speed, waypoint)
                        _write_collect_crash(status_root, message, cam_reasons)
                        print(f"collect stop {message}", flush=True)
                        run.stop("camera_warmup", message)
                        return 4
                    _tick_sleep(tick_mark)
                    tick_dt = _tick_elapsed(tick_mark)
                    continue
            _mk("sample_derive")
            mono = time.monotonic()
            due: dict[str, Any] = {}
            due_stamps: dict[str, Any] = {}
            for cid in cam_sched.tick(mono, list(frames)):
                due[cid] = frames[cid]
                if cid in stamps:
                    due_stamps[cid] = stamps[cid]
            _mk("cam_sched")
            train_gt = take_train_gt()
            _mk("take_train_gt")
            gt_dt = None if gt_prev_mono[0] is None else mono - gt_prev_mono[0]
            gt_prev_mono[0] = mono
            gt_bases = sorted({gid.rsplit("_", 1)[0] for gid in train_gt} & set(due))
            gt_keep = gt_gate.select(gt_dt, gt_bases)
            for gid, garr in train_gt.items():
                base = gid.rsplit("_", 1)[0]
                if base in due and base in gt_keep:
                    due[gid] = garr
                    if base in due_stamps:
                        due_stamps[gid] = due_stamps[base]
                    if not sem_classes_written and gid.endswith("_sem"):
                        from python.data.raw_frames import write_sem_classes

                        write_sem_classes(out, getattr(cams.get(base), "gvd_sem_palette", None))
                        sem_classes_written = True
            _mk("gt_gate")
            if meter.frames == 0 and due:
                print(
                    f"collect first tick cams={sorted(due)} bytes={frame_nbytes(due)}",
                    flush=True,
                )
            heading = None
            label_pc0 = time.perf_counter()
            if direction is not None:
                heading = heading_from_dir(direction[0], direction[1])
            hit = None
            if pos is not None and roads:
                hit, label_hit, _refused = follow_label(
                    roads,
                    float(pos[0]),
                    float(pos[1]),
                    heading,
                    follow,
                    speed_mps_f or 0.0,
                    label_hit,
                )
            if _PROFILE_STAGES["on"]:
                ticks.note(label_s=round(time.perf_counter() - label_pc0, 6))
            _mk("label")
            driving = car_is_driving(speed_mps_f, dir_z, up_z, TIP_DIR_Z_LIVE)
            if not segment_open:
                if driving:
                    segment_open = True
                    live.reset()
                    clock = place_excursion_clock(clock, persist=gap_persist, fresh=new_clock)
                    # A new segment or a respawn: the next refusal is a new blocked stretch.
                    weave_stats.end_stretch()
                    lane_change_run = None
                    last_ai = None
                    held_tag = None
                    print(f"collect driving {segment_id}", flush=True)
                else:
                    if route_driver is not None and not waypoint and route_driver.active:
                        # A spawn or recover leaves the car at rest: the route's window goes out now, not the plain span.
                        from python.collect.long_route import ROUTE_AI_KEY, drive_tick

                        if last_ai is None and route_driver.lines_sent:
                            route_driver.reset_send()
                        pre_cmds: list[str] = []
                        if drive_tick(route_driver, pos, speed, pre_cmds.append):
                            last_ai = ROUTE_AI_KEY
                        for command in pre_cmds:
                            try:
                                _queue(vehicle, command)
                                ai_cmd = control_log.ai_cmd_state(ai_cmd, command)
                            except Exception as exc:
                                last_error = f"{type(exc).__name__}: {exc}"
                        if not route_driver.active:
                            last_ai = None  # finished or abandoned at rest: the plain span send runs from the next tick
                            print(f"collect route {segment_id} driver {route_driver.summary()}", flush=True)
                        if route_driver.deck_error:
                            last_error = f"{segment_id} {route_driver.deck_error}"
                            print(f"collect route {segment_id} following {route_driver.deck_error}", flush=True)
                            code = _abort("wrong_deck")
                            if code is not None:
                                return code
                            _tick_sleep(tick_mark)
                            tick_dt = _tick_elapsed(tick_mark)
                            continue
                    elif last_ai is None:
                        for command in ai_commands(speed, waypoint, traffic=False):
                            try:
                                _queue(vehicle, command)
                                ai_cmd = control_log.ai_cmd_state(ai_cmd, command)
                            except Exception as exc:
                                last_error = f"{type(exc).__name__}: {exc}"
                        last_ai = (round(speed, 3), waypoint, "cruise", 1, map_name)
                        print(
                            f"collect ai speed={speed:.0f} m/s route={waypoint or map_name or 'span'} "
                            f"excursion=cruise",
                            flush=True,
                        )
                    since_spawn[0] += tick_dt
                    why = live.update(
                        tick_dt,
                        speed_mps_f,
                        dir_z,
                        damage_f,
                        ai_should_move=True,
                        up_z=up_z,
                        tip_z=TIP_DIR_Z_LIVE,
                    )
                    why = defer_stationary(why, stall_respawn_s, live.slow_s, _can_stall_respawn())
                    if why in ("", "stationary") and stall_respawn_due(
                        stall_respawn_s, live.slow_s, since_spawn[0], _can_stall_respawn()
                    ):
                        if not _stall_respawn(now):
                            why = "stationary"
                        else:
                            _tick_sleep(tick_mark)
                            tick_dt = _tick_elapsed(tick_mark)
                            continue
                    if why:
                        code = _abort(why)
                        if code is not None:
                            return code
                        _tick_sleep(tick_mark)
                        tick_dt = _tick_elapsed(tick_mark)
                        continue
                    _tick_sleep(tick_mark)
                    tick_dt = _tick_elapsed(tick_mark)
                    continue
            _mk("driving_pre_impact")
            # A crash shows as a speed drop between two ticks. Stop the move now
            # and respawn if the car stays stopped, instead of the 10 s stall.
            impact_decel = impact.update(tick_dt, speed_mps_f, settling=settle.active(done_s))
            impact_event: dict[str, Any] | None = None
            if impact_decel is not None:
                pre_t, pre_i = impact.pre_window()
                impact_event = {
                    "kind": "impact",
                    "t": round(float(now), 6),
                    "i": None,
                    "pre_t0": None if pre_t is None else round(float(pre_t), 6),
                    "pre_i0": pre_i,
                    "decel_mps2": round(float(impact_decel), 2),
                    "speed_before_mps": impact.speed_before,
                    "speed_after_mps": speed_mps_f,
                    "segment": segment_id,
                    "excursion": clock.phase,
                    "abort_t0": (
                        round(float(abort_t0), 6) if clock.phase == "abort" and abort_t0 is not None else None
                    ),
                    "pos": pos,
                }
                before_txt = "na" if impact.speed_before is None else format(impact.speed_before, ".1f")
                after_txt = "na" if speed_mps_f is None else format(speed_mps_f, ".1f")
                print(
                    f"collect impact {segment_id} decel={impact_decel:.1f} m/s2 "
                    f"v={before_txt}->{after_txt} excursion={clock.phase}",
                    flush=True,
                )
                if clock.phase in ACTIVE:
                    clock.force_abort("impact")
                line_left_m = None
                impact_respawns["impacts"] += 1
            elif impact.drove_off():
                _impact_end("drove_on", now)
            if clock.phase not in ACTIVE:
                plan_v, plan_phase, plan_overspeed_noted = None, "", False
            elif plan_v is not None and clock.phase == plan_phase and overspeed(speed_mps_f, plan_v):
                # Faster than the line was shaped for. A weave or lane change goes
                # back to the lane now. A recover is already the way back: aborting
                # it hands the return to the unshaped lane keeper, so it is logged.
                if clock.phase in ("weave", "lane_change"):
                    print(f"collect excursion {segment_id} {clock.phase} abort overspeed "
                          f"v_meas={speed_mps_f:.1f} v_plan={plan_v:.1f}", flush=True)
                    weave_stats.abort(clock.phase, "overspeed", plan_v)
                    clock.force_abort("overspeed")
                    line_left_m = None
                    plan_v, plan_phase = None, ""
                elif not plan_overspeed_noted:
                    print(f"collect excursion {segment_id} recover overspeed v_meas={speed_mps_f:.1f} "
                          f"v_plan={plan_v:.1f} (logged; the recover continues)", flush=True)
                    weave_stats.overspeed_logged += 1
                    plan_overspeed_noted = True
            if lane_change_run is not None and clock.phase == "lane_change":
                lane_change_run["covered_m"] += max(0.0, float(speed_mps_f or 0.0)) * tick_dt
            if line_left_m is not None:
                if clock.phase not in ACTIVE:
                    line_left_m = None
                else:
                    line_left_m -= max(0.0, float(speed_mps_f or 0.0)) * tick_dt
                    if line_left_m <= LINE_END_MARGIN_M:
                        print(f"collect excursion {segment_id} {clock.phase} line end, back to lane", flush=True)
                        clock.force_abort("line_end")
                        line_left_m = None
            _mk("impact_excursion_pre")
            # LATERAL FRAME: ref node (state pos), gt_origin state_pos_ref_node. This live label
            # stays ref-frame; training labels are relabelled offline in the body-centreline
            # frame (scripts/relabel_v103.py, python/debug/vehicle_origin.py).
            # Label from the painted lines the camera sees. The nav-spline hit
            # still drives the excursion controller below, but it is not a label:
            # road_invisible AI splines split into equal 1/1 lanes are not the paint.
            if painted:
                tech = tech_from_painted(
                    painted.lane_at(pos, direction, tracker=lane_track)
                    if pos is not None and direction is not None
                    else []
                )
            else:
                tech = tech_from_hit(None, None, None, None)
            lanes_here = road_lanes(roads, hit)
            # LATERAL FRAME: ref node. body_past_paint_edge treats this origin as the body centre;
            # that check moves to the centreline frame in a follow-up (PR B).
            # The painted lane at the car (y = 0), vehicle frame: the weave's
            # lane edges and width. Same DecalRoad source as the labels.
            paint_lane_now: tuple[float, float] | None = None
            if painted and pos is not None and direction is not None:
                got = painted.lane_at(pos, direction, ys=(0.0,))
                paint_lane_now = got[0] if got else None
            if clock.phase == "weave" and paint_lane_now is None:
                paint_lost_s += tick_dt
            else:
                paint_lost_s = 0.0
            paint_w_now = None if paint_lane_now is None else float(paint_lane_now[1]) - float(paint_lane_now[0])
            # A missing label is an ambiguous tick, not a junction. Aborting the
            # weave on it turned every masked sample into a failed excursion.
            junction = False if hit is None else near_junction(
                hit,
                roads,
                None if pos is None else float(pos[0]),
                None if pos is None else float(pos[1]),
                heading,
            )
            _mk("tech_paint_junction")
            window_ok = True
            start_kind: str | None = None
            if (
                excursions_on
                and not waypoint
                and driving
                and clock.phase == "cruise"
                and clock.phase_t + tick_dt >= clock.gap_s
                and pos is not None
            ):
                # The gate builds the line the start below would send: the
                # same sent_line_args, with the move the clock will start
                # (start_move: its real direction). A refused line keeps
                # cruising instead of opening the gate and aborting no_path.
                start_move = clock.start_move(clock.peek_kind(lanes_here), lanes_here)
                kind = start_move.phase
                gate = gate_reason(
                    roads, hit, float(pos[0]), float(pos[1]), heading, kind, v_plan,
                    weave_lane_w=paint_w_now, half_width_m=ego_half_w, paint_lane=paint_lane_now,
                    line=_line_args(pos, heading, start_move, hit, v_plan, paint_lane_now, ego_half_w),
                )
                if gate != "open" and kind != "weave":
                    # A lane change needs a second lane and a clear stretch.
                    # An in-lane weave does not.
                    start_move = clock.start_move("weave", lanes_here)
                    weave = gate_reason(
                        roads, hit, float(pos[0]), float(pos[1]), heading, "weave", v_plan,
                        weave_lane_w=paint_w_now, half_width_m=ego_half_w, paint_lane=paint_lane_now,
                        line=_line_args(pos, heading, start_move, hit, v_plan, paint_lane_now, ego_half_w),
                    )
                    kind = "weave"
                    gate = weave
                if kind == "weave" and gate == "open" and paint_lane_now is None:
                    gate = "no_paint"  # no painted lane at the car: no lane edge to weave inside
                if args.weave_guard and gate == "open":
                    gate = weave_guard_reason(
                        paint_share(tech),
                        fork_ahead_m(roads, hit, float(pos[0]), float(pos[1]), heading),
                        weave_paint_min,
                        JUNCTION_AHEAD_M,
                    )
                start_kind = kind
                window_ok = gate == "open"
                if not window_ok and not clock.reason:
                    weave_stats.refuse(gate, v_plan)  # one attempt; a blocked stretch counts once
                now_gate = time.monotonic()
                if gate != gate_note or now_gate - gate_log_t >= 5.0:
                    word = "open" if gate == "open" else f"blocked {gate}"
                    print(f"collect gate {segment_id} {kind} {word} v_plan={v_plan:.1f}", flush=True)
                    gate_note = gate
                    gate_log_t = now_gate
            _mk("gate")
            if excursions_on and not waypoint and driving:
                paved = road_for(roads, hit) if hit is not None else None
                move = clock.update(
                    tick_dt,
                    offset_m=None if hit is None else hit.lane_offset_m,
                    heading_rad=None if hit is None else hit.heading_err_rad,
                    lane_width_m=None if hit is None else hit.lane_width_m,
                    off_road=bool(hit.off_road) if hit is not None else False,
                    near_junction=junction,
                    traffic=False,
                    n_lanes=lanes_here,
                    window_ok=window_ok,
                    start_kind=start_kind,
                    road_offset_m=None if hit is None else hit.offset_m,
                    road_width_m=None if paved is None else paved.width_m,
                    speed_mps=v_plan,
                    # Weave abort (lane_edge): a body edge (vehicle-frame x =
                    # +/- ego_half_w around the state pos ref node) more than
                    # EDGE_M past the painted lane line at the car
                    # (PaintedLanes.lane_at, y = 0: level DecalRoad paint). Not
                    # the navgraph lane split, which is the whole AI corridor.
                    half_width_m=ego_half_w,
                    paint_lane=paint_lane_now,
                    paint_lost=paint_lost_s >= PAINT_LOST_S,
                )
            else:
                move = Excursion("cruise", 0.0, 0.0, 1, "")
            _mk("clock_update")
            if lane_change_run is not None and clock.phase != "lane_change":
                if clock.phase == "recover":
                    # LANE_CHANGE_S is up. A slow car has not reached the end of the ramp.
                    covered, ramp = lane_change_run["covered_m"], lane_change_run["ramp_m"]
                    complete = covered + 1e-6 >= ramp
                    if not complete:
                        meas_txt = "na" if speed_mps_f is None else format(speed_mps_f, ".1f")
                        print(f"collect excursion {segment_id} lane_change_incomplete covered={covered:.0f}m "
                              f"ramp={ramp:.0f}m v_meas={meas_txt} v_plan={lane_change_run['v_plan']:.1f}", flush=True)
                    weave_stats.lane_change_end(complete)
                lane_change_run = None
            resolved = held_tag if held_tag is not None and held_tag.phase == move.phase else move
            path = None
            ai_key = (round(speed, 3), waypoint, resolved.phase, resolved.direction, map_name)
            if (
                driving
                and last_ai != ai_key
                and excursions_on
                and not waypoint
                and move.phase in ACTIVE
                and pos is not None
            ):
                path_info: dict[str, Any] = {}
                path, used = build_sent_line(
                    roads, _line_args(pos, heading, move, hit, v_plan, paint_lane_now, ego_half_w), path_info,
                )
                road = road_for(roads, hit)
                spec = None if path is None else targets_for(
                    move.phase,
                    used,
                    None if hit is None else hit.lane_width_m,
                    lane_id=0 if hit is None else int(getattr(hit, "lane_id", 0) or 0),
                    road_width_m=None if road is None else float(road.width_m),
                    speed_mps=v_plan,
                    weave_lane_w=paint_w_now,
                    half_width_m=ego_half_w,
                )
                if spec is not None and move.phase == "weave" and path_info.get("amp_m") is not None:
                    amp_sent = float(path_info["amp_m"])
                    spec = (int(used) * amp_sent, -int(used) * math.atan(amp_sent * 2.0 * math.pi / float(path_info["wave_m"])))
                elif spec is not None and path_info.get("heading_rad") is not None:
                    # Cosine ramp: the tag heading is the sent line's peak heading.
                    spec = (float(spec[0]), math.copysign(float(path_info["heading_rad"]), float(spec[1])))
                speeds_txt = (f"v_plan={v_plan:.1f} v_meas={'na' if v_meas is None else format(v_meas, '.1f')} "
                              f"v_target={speed:.1f}")
                if v_src == "target_fallback":
                    print(f"collect {move.phase} {segment_id} no measured speed; v_plan=v_target={speed:.1f}", flush=True)
                if path is not None and move.phase == "weave" and path_info:
                    print(
                        f"collect weave {segment_id} {speeds_txt} amp={path_info.get('amp_m', 0.0):.2f}m "
                        f"wave={path_info.get('wave_m', 0.0):.0f}m line={path_info.get('length_m', 0.0):.0f}m "
                        f"lat_acc={path_info.get('lat_acc_mps2', 0.0):.2f} m/s2 "
                        f"(with road {path_info.get('total_lat_acc_mps2', 0.0):.2f}) shrunk={path_info.get('shrunk', 0)} "
                        f"{clock.gap_log()}",
                        flush=True,
                    )
                elif path is not None and path_info:
                    print(
                        f"collect {move.phase} {segment_id} {speeds_txt} delta={path_info.get('delta_m', 0.0):.2f}m "
                        f"ramp={path_info.get('ramp_m') or 0.0:.0f}m line={path_info.get('length_m', 0.0):.0f}m "
                        f"lat_acc={path_info.get('lat_acc_mps2', 0.0):.2f} m/s2 "
                        f"(with road {path_info.get('total_lat_acc_mps2', 0.0):.2f}) "
                        f"{clock.gap_log()}",
                        flush=True,
                    )
                if path is None or spec is None:
                    why_refused = str(path_info.get("refused") or ("narrow" if path is not None else "no_path"))
                    print(f"collect {move.phase} {segment_id} refused {why_refused} {speeds_txt} "
                          f"lat_acc={path_info.get('lat_acc_mps2', 0.0):.2f} m/s2", flush=True)
                    weave_stats.refuse(why_refused, v_plan)
                    resolved = clock.force_abort("no_path")
                    path = None
                    plan_v, plan_phase = None, ""
                else:
                    if plan_v is None or plan_phase != move.phase:
                        wave_sent = float(path_info.get("wave_m") or 0.0)
                        weave_stats.start(
                            move.phase, v_plan, direction=int(used),
                            one_sided=move.phase == "weave" and wave_sent > 0.0
                            and float(path_info.get("length_m") or 0.0) <= 0.5 * wave_sent + 1.0,
                        )
                        plan_overspeed_noted = False
                        if move.phase == "lane_change" and path_info.get("ramp_m") is not None:
                            lane_change_run = {
                                "covered_m": 0.0,
                                "ramp_m": float(path_info["ramp_m"]),
                                "delta_m": float(path_info.get("delta_m") or 0.0),
                                "v_plan": float(v_plan),
                            }
                    plan_v, plan_phase = v_plan, move.phase
                    clock.direction = int(used)
                    resolved = Excursion(move.phase, float(spec[0]), float(spec[1]), int(used), move.reason)
                ai_key = (round(speed, 3), waypoint, resolved.phase, resolved.direction, map_name)
            _mk("ai_plan")
            send_ai = last_ai != ai_key
            if not driving and not waypoint and last_ai is not None:
                send_ai = False
            if route_driver is not None and not waypoint:  # not gated on "driving": a car at rest (after a spawn or recover) must get its window
                from python.collect.long_route import ROUTE_AI_KEY, drive_tick

                was_active = route_driver.active
                # Only start a new set_line when none is in flight. Resetting here
                # when the at-rest tick already sent the remaining route would
                # teleport (Tech driveUsingPath(script) snaps to script[1]).
                if was_active and last_ai is None and route_driver._sent_at is None:
                    route_driver.reset_send()  # a spawn or recover that has not yet sent a line
                route_cmds: list[str] = []
                # While the route is active the driver owns the AI: the plain span/excursion send stays off.
                if drive_tick(route_driver, pos, speed, route_cmds.append):
                    send_ai = False
                    last_ai = ROUTE_AI_KEY
                for command in route_cmds:
                    try:
                        _queue(vehicle, command)
                        ai_cmd = control_log.ai_cmd_state(ai_cmd, command)
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                if was_active and not route_driver.active:
                    last_ai = None  # route finished or abandoned: the normal AI send resumes next tick
                    print(f"collect route {segment_id} driver {route_driver.summary()}", flush=True)
                if route_driver.deck_error:
                    last_error = f"{segment_id} {route_driver.deck_error}"
                    print(f"collect route {segment_id} following {route_driver.deck_error}", flush=True)
                    cam_sched.undo()
                    code = _abort("wrong_deck")
                    if code is not None:
                        return code
                    tick_dt = 0.1
                    continue
            _mk("route_driver")
            if send_ai:
                commands = (
                    excursion_commands(
                        speed,
                        resolved.phase,
                        resolved.direction,
                        traffic=False,
                        path=path,
                    )
                    if excursions_on and not waypoint
                    else ai_commands(speed, waypoint, traffic=False)
                )
                for command in commands:
                    try:
                        _queue(vehicle, command)
                        ai_cmd = control_log.ai_cmd_state(ai_cmd, command)
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                last_ai = ai_key
                held_tag = resolved
                if args.weave_guard:
                    sent_line = path if excursions_on and not waypoint and resolved.phase in ACTIVE else None
                    line_left_m = polyline_length(sent_line) if sent_line else None
                gap_note = f" {clock.gap_log()}" if resolved.phase in ACTIVE else ""
                print(
                    f"collect ai speed={speed:.0f} m/s route={waypoint or map_name or 'span'} "
                    f"excursion={resolved.phase}{gap_note}",
                    flush=True,
                )
            _mk("send_ai")
            move = resolved
            if lane_change_run is not None and move.phase == "lane_change":
                # The label heading is the peak the sent line has reached so far:
                # the full ramp peak from the ramp midpoint on, less for a car that
                # is short of it (a lane change that ends incomplete).
                reached = ramp_heading_reached(
                    lane_change_run["delta_m"], lane_change_run["ramp_m"], lane_change_run["covered_m"]
                )
                move = dataclasses.replace(move, target_heading_rad=math.copysign(reached, move.target_heading_rad))
            if clock.phase == "abort":
                if abort_t0 is None:
                    abort_t0 = now
            else:
                abort_t0 = None
            since_spawn[0] += tick_dt
            why = live.update(
                tick_dt,
                speed_mps_f,
                dir_z,
                damage_f,
                ai_should_move=not bool(waypoint),
                up_z=up_z,
                tip_z=TIP_DIR_Z_LIVE,
            )
            why = defer_stationary(why, stall_respawn_s, live.slow_s, _can_stall_respawn())
            _mk("live_update")
            if impact_respawn_due:
                # Logged impact on the previous tick (its row is written):
                # respawn now instead of driving on damaged.
                impact_respawn_due = False
                if not why:
                    _impact_end("impact_respawn", now)
                    if _impact_respawn(now):
                        tick_dt = 0.1
                        continue
                    why = "impact"
            if (
                why in ("", "stationary")
                and not impact.should_respawn()
                and stall_respawn_due(stall_respawn_s, live.slow_s, since_spawn[0], _can_stall_respawn())
            ):
                _impact_end("stall_respawn", now)
                if _stall_respawn(now):
                    tick_dt = 0.1
                    continue
                why = "stationary"
            if not why and impact.should_respawn():
                print(
                    f"collect impact {segment_id} stopped {impact.stall_s:.1f}s after the impact, respawning",
                    flush=True,
                )
                why = "impact"
            if why:
                if impact_event is not None:
                    # This tick aborts before its row is written: name the
                    # last written row so every impact maps to a real row.
                    impact_event["i"] = last_row_i
                    impact_event["i_row"] = "previous"
                    append_jsonl(out / IMPACTS_FILE, impact_event)
                    impact_event = None
                    if impact_respawn_on:
                        impact_respawns["abort_same_tick"] += 1  # the abort below respawns it
                _impact_end("respawn" if why == "impact" else why, now)
                # A tick that is not written puts its phases back.
                cam_sched.undo()
                code = _abort(why)
                if code is not None:
                    return code
                tick_dt = 0.1
                continue
            _mk("why_checks")
            tags = {
                "segment": segment_id,
                "map": map_name or None,
                "excursion": move.as_tag(),
            }
            if _CAPTURE_BRACKET["on"]:
                tags["tick_pc"] = tick_pc
            if spawn_kind:
                tags["spawn_type"] = spawn_kind
                tags["spawn_paint_cov"] = None if spawn_cov is None else round(float(spawn_cov), 3)
            if mark_recover:
                tags["recover"] = True
                mark_recover = False
            settle_on = settle.active(done_s)
            if live.slow_s > 0.0:
                tags["stall"] = True
                tags["stall_s"] = round(float(live.slow_s), 2)
            if impact_decel is not None:
                tags["impact"] = True
                tags["impact_decel_mps2"] = round(float(impact_decel), 2)
            tags["veh"] = sample.get("veh") or {}
            tags["imu"] = probe["imu"]
            tags["ai_in_src"] = probe["ai_in_src"]
            tags["ai_cmd"] = dict(ai_cmd)
            tags["road"] = control_log.road_tag(hit, lanes_here)
            tags["traffic"] = traffic_now
            tags["gt_stride"] = int(gt_gate.stride)
            if stepper is not None:
                # sim_t is the very value written as ego.sim_t below: one clock (State.time).
                tags["stepped"] = stepped_block(
                    sample.get("sim_t"), stepper.steps, {c: i for c, i in settle_info.items() if c in due}, stepped_prev_sig,
                )
                # Capture stamp on the pose's clock (python/data/capture_stamp.stepped_stamp): the settled,
                # paused frame is stamped with this row's ego.sim_t (cap_clock sim_state); unsettled or stale
                # frames are unstamped. Replaces the per-read perf bracket for these cameras (and their GT,
                # which share the stamp dict).
                for cid, cam_info in tags["stepped"]["cams"].items():
                    if isinstance(due_stamps.get(cid), dict):
                        due_stamps[cid].update(stepped_stamp(sample.get("sim_t"), cam_info, speed_mps_f))
            _mk("tags")
            if ctl_meta_for != spawn_seq:
                meta = control_log.parse_ve_meta(_ask_vehicle(vehicle, control_log.VE_META_PROBE))
                # A spawned ego is the model the spawn asked for; the live object (maybe None)
                # only names the car a single-level run found already there.
                model_now = (ego["model"] if ego_spawned else None) or vehicle_model(vehicle)
                spec = {"part_config": ego["part_config"]} if ego_spawned else {}
                tags["veh_meta"] = {"model": model_now, **spec, **meta}
                if model_now and model_now != camera_rig and model_now not in rig_warned:
                    rig_warned.add(model_now)
                    print(f"collect WARNING camera rig calibrated on {camera_rig}, ego model is {model_now}: "
                          "config/cameras.yaml mounts are unproven on this car", flush=True)
            _mk("veh_meta")
            row_i = None if row_base is None else int(row_base) + int(getattr(writer, "enqueued", 0) or 0)
            if settle_on and due:
                settle.stamp(tags, done_s, now, row_i)
            _mk("row_i_settle")
            q_before = writer.stats()
            _mk("stats_before")
            submit_mark = time.perf_counter()
            queued = False
            if due:
                queued = writer.submit(
                due,
                t=now,
                timestamps=due_stamps,
                ego={
                    "speed_mps": speed_mps_f,
                    "yaw_rate": sample.get("yaw_rate"),
                    "damage": damage_f,
                    "pos": pos,
                    "dir": direction,
                    "up": up_vec,
                    "x": None if pos is None else pos[0],
                    "y": None if pos is None else pos[1],
                    "vel": sample.get("vel"),
                    "sim_t": sample.get("sim_t"),
                    **({"pc_before": round(ego_pc0, 6), "pc_after": round(ego_pc1, 6)}
                       if _CAPTURE_BRACKET["on"] else {}),
                },
                wheel={
                    "steer": sample.get("steer"),
                    "steer_angle_deg": sample.get("steer_angle_deg"),
                    "steer_ai": probe["steer_ai"],
                },
                pedals={
                    "throttle": sample.get("throttle"),
                    "brake": sample.get("brake"),
                    "throttle_ai": probe["throttle_ai"],
                    "brake_ai": probe["brake_ai"],
                    "throttle_applied": sample.get("throttle_applied"),
                    "brake_applied": sample.get("brake_applied"),
                    "parkingbrake": sample.get("parkingbrake"),
                    "parkingbrake_ai": probe["parkingbrake_ai"],
                    "clutch": sample.get("clutch"),
                    "clutch_ai": probe["clutch_ai"],
                },
                tech=tech,
                driver="beamng_ai",
                tags=tags,
            )
            ticks.add("submit_s", time.perf_counter() - submit_mark)
            _MARKS.skip()
            q_after_stats = writer.stats() or {}
            _mk("stats_after")
            write_err = q_after_stats.get("error")
            if write_err:
                _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                print(f"collect stop writer_failed {write_err}", flush=True)
                run.stop("writer_failed", str(write_err))
                return 2
            ticks.note(
                row=bool(queued),
                cams=len(due),
                q=int(q_before.get("queue_depth") or 0),
                q_after=int(q_after_stats.get("queue_depth") or 0),
                q_mb=round(float(q_before.get("queue_bytes") or 0) / (1024.0 ** 2), 1),
                enc_s=q_before.get("encode_s_last"),
                commit_s=q_before.get("commit_s_last"),
            )
            _mk("q_notes")
            if impact_event is not None:
                impact_event["i"] = row_i if queued else last_row_i
                impact_event["i_row"] = "impact" if queued else "previous"
                append_jsonl(out / IMPACTS_FILE, impact_event)
                impact_respawn_due = impact_respawn_on
            _mk("impact_io")
            yield_fire = False
            if queued:
                sig_pc0 = time.perf_counter()
                append_signal_tick(out / SIGNALS_FILE, bng, round(float(now), 6))
                _mk("signals")
                if _PROFILE_STAGES["on"]:
                    ticks.note(signals_s=round(time.perf_counter() - sig_pc0, 6))
                if "veh_meta" in tags:
                    ctl_meta_for = spawn_seq
                impact.note_row(now, row_i)
                last_row_i = row_i
                if spawn_deck is not None and spawn_road:
                    spawn_deck.note_time(spawn_road, min(0.5, tick_dt))
                yield_fire = yield_guard.update(
                    tick_dt, speed_mps_f, label_valid_at(tech, 10.0), settle.active(done_s)
                )
            _mk("post_row")
            if damage_f is not None:
                damage_seen = True
            elif not damage_seen and not damage_warned and meter.frames >= DAMAGE_WARN_ROWS:
                print(
                    f"collect damage sensor not reporting after {meter.frames} rows; damage abort inactive",
                    flush=True,
                )
                damage_warned = True
            if due and not queued:
                # A tick that is not written puts its phases back.
                # An empty due list is not a drop: no cameras were due.
                cam_sched.undo()
                print(
                    f"collect drop writer queue full cams={sorted(due)} "
                    f"{format_queue_line(writer.stats())}",
                    flush=True,
                )
            mask = tech.get("lane_gt_valid") or []
            try:
                gt_ok = float(sum(mask)) > 0.0
            except TypeError:
                gt_ok = False
            meter.note(set(frames), gt_ok)
            _mk("damage_meter")
            if yield_fire:
                # Cut the spawn or segment, never its rows. See --min-live-yield.
                rate = yield_guard.rate or 0.0
                yield_guard.cut()
                here = None if pos is None else [round(float(v), 2) for v in list(pos)[:3]]
                road_here = None if hit is None else (str(getattr(hit, "road_id", "") or "") or None)
                kind_was, road_was = spawn_kind or None, spawn_road
                can_respawn = vehicle is not None and spawn_deck is not None
                boundary = None if can_respawn else segment_boundary(
                    done_s + schedule_cut,
                    map_names,
                    segment_s,
                    map_weights or None,
                    None if target_s == float("inf") else target_s,
                )
                plan, new_cut = low_yield_plan(can_respawn, boundary, done_s, schedule_cut)
                if plan == "respawn":
                    mark = spawn_mark
                    # Off a route the pick must stay in the "spawn" type column (and settle as
                    # source=spawn). Pass "low_yield" only while a route is active, so the
                    # route guard can refuse it without treating it as a resume.
                    low_yield_src = "low_yield" if route_driver is not None and route_driver.active else "spawn"
                    spawn_err = _apply_spawn(True, low_yield_src)
                    if spawn_err:
                        last_error = spawn_err
                        _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                        _publish(None, speed, waypoint)
                        _write_collect_crash(status_root, last_error, {})
                        print(f"collect stop {last_error}", flush=True)
                        run.stop("spawn_failed", last_error)
                        return 2
                    if spawn_mark == mark:
                        plan = "keep"
                elif plan == "segment_end":
                    schedule_cut = new_cut
                    segment_open = False
                where = "na" if here is None else f"({here[0]:.1f},{here[1]:.1f},{here[2]:.1f})"
                print(
                    f"collect low_yield {segment_id} {kind_was or '-'} valid10={rate:.2f} "
                    f"< {yield_guard.min_yield:.2f} over {yield_guard.window_s:.0f}s moving pos={where} "
                    f"road={road_here or 'na'} spawn_road={road_was or 'na'} "
                    f"cut {yield_guard.in_a_row}/{yield_guard.max_cuts} -> {plan}",
                    flush=True,
                )
                append_jsonl(
                    out / CUTS_FILE,
                    {
                        "kind": "low_yield",
                        "t": round(float(now), 6),
                        "i": last_row_i,
                        "segment": segment_id,
                        "map": map_name or None,
                        "spawn_type": kind_was,
                        "spawn_road": road_was,
                        "road": road_here,
                        "pos": here,
                        "valid10": round(float(rate), 4),
                        "min_live_yield": yield_guard.min_yield,
                        "window_s": yield_guard.window_s,
                        "cut_in_a_row": yield_guard.in_a_row,
                        "action": plan,
                        "done_s": round(float(done_s), 3),
                    },
                )
                if yield_guard.paused:
                    print(
                        f"collect low_yield paused after {yield_guard.in_a_row} cuts in a row; "
                        f"cuts again after a {yield_guard.window_s:.0f}s window at or above "
                        f"{yield_guard.min_yield:.2f}",
                        flush=True,
                    )
                if plan == "respawn":
                    tick_dt = 0.1
                    continue
            elif (
                queued
                and recheck_due(recheck_s, done_s, recheck_mark)
                and spawn_deck is not None
                and spawn_deck.filtering()
                and vehicle is not None
                and not settle.active(done_s)
            ):
                # Respawn when the road the AI wandered onto is unpainted. Never drops rows.
                recheck_mark = done_s
                here = None if pos is None else [round(float(v), 2) for v in list(pos)[:3]]
                cov_now, road_now = spawn_deck.coverage_from(pos, direction)
                kind_was, road_was = spawn_kind or None, spawn_road
                type_now = None if road_now is None else spawn_deck.road_type(road_now, pos)
                plan = recheck_plan(cov_now, spawn_deck.min_paint_cov)
                new_road = new_type = None
                if plan == "respawn":
                    mark = spawn_mark
                    spawn_err = _apply_spawn(True, "recheck")
                    if spawn_err:
                        last_error = spawn_err
                        _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                        _publish(None, speed, waypoint)
                        _write_collect_crash(status_root, last_error, {})
                        print(f"collect stop {last_error}", flush=True)
                        run.stop("spawn_failed", last_error)
                        return 2
                    if spawn_mark == mark:
                        plan = "keep"
                    else:
                        new_road, new_type = spawn_road, spawn_deck.last_type
                where = "na" if here is None else f"({here[0]:.1f},{here[1]:.1f},{here[2]:.1f})"
                respawned = "" if new_road is None else f" new_road={new_road} new_type={new_type}"
                print(
                    f"collect recheck_cov {segment_id} {kind_was or '-'} "
                    f"paint_cov={'na' if cov_now is None else format(cov_now, '.2f')} "
                    f"min={spawn_deck.min_paint_cov:.2f} road={road_now or 'na'} road_type={type_now or 'na'} "
                    f"spawn_road={road_was or 'na'} pos={where}{respawned} -> {plan}",
                    flush=True,
                )
                append_jsonl(
                    out / CUTS_FILE,
                    recheck_record(
                        t=now,
                        i=last_row_i,
                        segment=segment_id,
                        map_name=map_name,
                        spawn_type=kind_was,
                        spawn_road=road_was,
                        road=road_now,
                        pos=here,
                        cov=cov_now,
                        min_cov=spawn_deck.min_paint_cov,
                        recheck_min=recheck_min,
                        action=plan,
                        done_s=done_s,
                        road_type=type_now,
                        new_spawn_road=new_road,
                        new_road_type=new_type,
                    ),
                )
                if plan == "respawn":
                    tick_dt = 0.1
                    continue
            _mk("yield_recheck")
            _tick_sleep(tick_mark)
            tick_dt = _tick_elapsed(tick_mark)
            done_s += tick_dt
            if not smoke_ok and done_s >= float(args.smoke_s):
                if not writer.wait_empty(30.0):
                    print("collect smoke failed ['writer did not finish']", flush=True)
                    run.stop("smoke_failed", "writer did not finish")
                    return 5
                issues = decode_issues(out)
                if issues:
                    print(f"collect smoke failed {issues}", flush=True)
                    run.stop("smoke_failed", str(issues))
                    return 5
                hz_now = _hz()
                print(
                    f"collect smoke ok t={done_s:.0f}s frames={meter.frames} hz={hz_now:.2f}",
                    flush=True,
                )
                smoke_ok = True
            now_m = time.monotonic()
            if now_m - last_disk >= DISK_CHECK_S:
                nbytes = _used_bytes()
                try:
                    free = check_data_path(out)
                except DataDriveError as exc:
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    print(
                        format_disk_line(done_s, nbytes, ceiling_gb_per_hour=ceiling_gb, hz=_hz()),
                        flush=True,
                    )
                    print(format_queue_line(writer.stats()), flush=True)
                    print(f"collect stop {exc}", flush=True)
                    run.stop("disk_low", str(exc))
                    return 3
                big = _largest_file(out)
                if big is not None and big[1] >= float(args.max_file_gib) * 1024.0 ** 3:
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(None, speed, waypoint)
                    detail = f"{big[0]} {big[1]} B >= {float(args.max_file_gib):g} GiB cap"
                    print(f"collect stop file_cap {detail}", flush=True)
                    run.stop("file_cap", detail)
                    return STOP_EXIT_FILE_CAP
                last_disk = now_m
                if now_m - last_print >= 60.0:
                    print(
                        format_disk_line(
                            done_s,
                            nbytes,
                            free,
                            ceiling_gb_per_hour=ceiling_gb,
                            hz=_hz(),
                        ),
                        flush=True,
                    )
                    print(format_queue_line(writer.stats()), flush=True)
                    if spawn_deck is not None:
                        print(f"collect {spawn_deck.summary_line()}", flush=True)
                    _save_progress(done_s, done_s if target_s == float("inf") else target_s)
                    _publish(free, speed, waypoint)
                    last_print = now_m
        _save_progress(done_s, target_s if target_s < float("inf") else done_s)
        _publish(None, speed_at(done_s, speeds), waypoint_at(done_s, names))
        print(format_disk_line(done_s, _used_bytes(), ceiling_gb_per_hour=ceiling_gb, hz=_hz()), flush=True)
        print(format_queue_line(writer.stats()), flush=True)
        if spawn_deck is not None:
            print(f"collect {spawn_deck.summary_line()}", flush=True)
        _say_repeats()
        if _flush_failed():
            return 2
        run.stop("target_reached")
        run.done_s = float(done_s)
        return 0
    finally:
        if writer is not None:
            report = writer.close()
            if isinstance(report, dict) and not report.get("ok", True):
                print(f"collect WARNING writer flush report {json.dumps(report, sort_keys=True)}", flush=True)
        ticks.close()
        if stepper is not None:
            stepper.close()  # always resume, also on an exception
        release_tech_beamngpy(bng)


# --cam-transport (set by main): "shmem" streams every camera through BeamNG.tech
# shared memory (stream_raw, no GE request); "socket" is the fallback that polls.
_CAM_TRANSPORT: dict[str, str] = {"mode": "shmem"}


def _camera_kwargs_for_transport(kwargs: dict[str, Any], transport: str) -> dict[str, Any]:
    """Shared memory on (default) or the socket fallback: no shmem, no streaming, poll_raw."""
    if transport == "socket":
        return {**kwargs, "is_using_shared_memory": False, "is_streaming": False}
    return {**kwargs, "is_using_shared_memory": True, "is_streaming": True}


def _attach_cameras(bng: Any, vehicle: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    from beamngpy.sensors import Camera  # type: ignore

    from python.sensors.cameras import (
        CAM_IDS,
        _attach_sem_palette,
        beamng_camera_sensor_kwargs,
        camera_clip_planes,
        camera_update_priority,
        camera_update_s,
        yaw_pitch_to_dir_up,
    )
    from python.sensors.tech import gvd_to_bng_vehicle

    origin = cfg.get("origin_offset") or [0.0, 0.0, 0.0]
    attached: dict[str, Any] = {}
    for spec in cfg.get("cameras") or []:
        if not isinstance(spec, dict):
            continue
        cid = str(spec.get("id") or "")
        if cid not in CAM_IDS:
            continue
        keep = _ATTACH_ONLY["ids"]
        if keep is not None and cid not in keep:
            continue
        pos = list(spec.get("pos_m") or [0.0, 1.2, 1.2])
        pos = [float(pos[0]) + float(origin[0]), float(pos[1]) + float(origin[1]), float(pos[2]) + float(origin[2])]
        yaw = float(spec.get("yaw_deg") or 0.0)
        pitch = float(spec.get("pitch_deg") or 0.0)
        direction, up = yaw_pitch_to_dir_up(yaw, pitch)
        res = spec.get("live_res") or [640, 480]
        near_m, far_m = camera_clip_planes(spec, cid=cid, defaults={"near_m": cfg.get("near_m", 0.05)})
        kwargs = beamng_camera_sensor_kwargs(
            pos=gvd_to_bng_vehicle(*pos),
            direction=gvd_to_bng_vehicle(*direction),
            up=gvd_to_bng_vehicle(*up),
            fov_v=float(spec.get("fov_v") or 70.0),
            resolution=(int(res[0]), int(res[1])),
            update_s=camera_update_s(spec, cid=cid),
            near_m=near_m,
            far_m=far_m,
            shmem=True,
            streaming=True,
            rgb_only=True,
            update_priority=camera_update_priority(spec, cid=cid),
            cid=cid,
            train_gt=bool(spec.get("train_gt")),
        )
        transport = _CAM_TRANSPORT["mode"]
        attached[cid] = Camera(f"gvd_collect_{cid}", bng, vehicle, **_camera_kwargs_for_transport(kwargs, transport))
        _mark_transport(attached[cid], transport)
        if spec.get("train_gt"):
            _attach_sem_palette(attached[cid], bng)
    chase = cfg.get("chase_camera")
    if isinstance(chase, dict) and chase.get("enabled"):
        # Recording-only chase camera (--chase-cam): behind and above the ego,
        # follows its yaw. Same kwargs path as the rig; never in CAM_IDS.
        cid = str(chase.get("id") or "chase")
        pos = list(chase.get("pos_m") or [0.0, -8.0, 4.0])
        direction, up = yaw_pitch_to_dir_up(float(chase.get("yaw_deg") or 0.0), float(chase.get("pitch_deg") or 0.0))
        res = chase.get("live_res") or [640, 360]
        near_m, far_m = camera_clip_planes(chase, cid=cid, defaults={"near_m": cfg.get("near_m", 0.05)})
        kwargs = beamng_camera_sensor_kwargs(
            pos=gvd_to_bng_vehicle(*[float(v) for v in pos]),
            direction=gvd_to_bng_vehicle(*direction),
            up=gvd_to_bng_vehicle(*up),
            fov_v=float(chase.get("fov_v") or 60.0),
            resolution=(int(res[0]), int(res[1])),
            update_s=camera_update_s(chase, cid=cid),
            near_m=near_m,
            far_m=far_m,
            shmem=True,
            streaming=True,
            rgb_only=True,
            update_priority=camera_update_priority(chase, cid=cid),
            cid=cid,
            train_gt=bool(chase.get("train_gt")),
        )
        transport = _CAM_TRANSPORT["mode"]
        attached[cid] = Camera(f"gvd_collect_{cid}", bng, vehicle, **_camera_kwargs_for_transport(kwargs, transport))
        _mark_transport(attached[cid], transport)
        if chase.get("train_gt"):
            _attach_sem_palette(attached[cid], bng)
    if "main" not in attached:
        raise RuntimeError("main camera did not attach")
    return attached


def _mark_transport(cam: Any, transport: str) -> None:
    try:
        cam.gvd_transport = transport
    except Exception:  # noqa: BLE001 — a sensor object without attributes reads as shmem
        pass


def _camera_resolution(cam: Any) -> tuple[int, int] | None:
    res = getattr(cam, "resolution", None)
    if res is None:
        return None
    try:
        width, height = int(res[0]), int(res[1])
    except (TypeError, ValueError, IndexError):
        return None
    if width < 1 or height < 1:
        return None
    return width, height


def _own_probe_buffers(raw: Any) -> Any:
    """Probe-only owning copy of stream_raw memoryviews / non-owning arrays."""
    import numpy as np

    if isinstance(raw, memoryview):
        return bytes(raw)
    if isinstance(raw, (bytearray, bytes)):
        return bytes(raw)
    if isinstance(raw, np.ndarray):
        return np.array(raw, copy=True)
    if isinstance(raw, dict):
        return {k: _own_probe_buffers(v) for k, v in raw.items()}
    return raw


def _read_camera(cid: str, cam: Any, window: dict[str, Any] | None = None) -> tuple[Any, str, Any]:

    """One picture, why it was dropped, and the raw reading for its timestamp.

    Live grab reads shared memory with ``stream_raw``. ``poll`` is a
    game-engine round trip per camera; eight of those, plus the 0.1 s
    sleep, is the ~2.3 Hz collect loop. A streaming camera has no picture
    in the poll reply.
    """
    import numpy as np

    from python.sensors.cameras import colour_to_bgr, frame_is_unrendered

    resolution = _camera_resolution(cam)
    raw: Any = None
    how = "poll"
    # ``window``: time.monotonic() right before and right after the BeamNG
    # call, and time.time() after it. The frame was captured inside it.
    # ``perf_before``/``perf_after`` (time.perf_counter(), inside the
    # monotonic pair) only time the call: on Windows the monotonic pair can
    # read equal (15.6 ms clock).
    window = {} if window is None else window
    if getattr(cam, "gvd_transport", "shmem") == "socket" and callable(getattr(cam, "poll_raw", None)):
        # --cam-transport socket: the picture comes back in the PollCamera reply
        # (no shared memory). One GE round trip per camera; never run in parallel.
        how = "poll_raw"
        window["mono_before"] = time.monotonic()
        window["perf_before"] = time.perf_counter()
        try:
            raw = cam.poll_raw()
        except Exception as exc:
            return None, f"poll_raw {type(exc).__name__}: {exc}", None
        finally:
            window["perf_after"] = time.perf_counter()
            window["mono_after"] = time.monotonic()
            window["wall"] = time.time()
    elif callable(getattr(cam, "stream_raw", None)):
        how = "stream_raw"
        window["mono_before"] = time.monotonic()
        window["perf_before"] = time.perf_counter()
        try:
            raw = cam.stream_raw()
        except Exception as exc:
            return None, f"stream_raw {type(exc).__name__}: {exc}", None
        finally:
            window["perf_after"] = time.perf_counter()
            window["mono_after"] = time.monotonic()
            window["wall"] = time.time()
    elif callable(getattr(cam, "poll", None)):
        window["mono_before"] = time.monotonic()
        window["perf_before"] = time.perf_counter()
        try:
            raw = cam.poll()
        except Exception as exc:
            return None, f"poll {type(exc).__name__}: {exc}", None
        finally:
            window["perf_after"] = time.perf_counter()
            window["mono_after"] = time.monotonic()
            window["wall"] = time.time()
    else:
        return None, "no stream_raw or poll", None
    if raw is None:
        return None, f"{how} returned None", None
    # Probe: time the zero-copy slice vs an owning copy separately. On main,
    # stream_raw is a live memoryview (~4 µs); the first real pixel read is
    # later, in colour_to_bgr. When --profile-stages, copy buffers here so
    # fetch_s is the memcpy and decode_s is colour_to_bgr alone.
    pb, pa = window.get("perf_before"), window.get("perf_after")
    window["slice_s"] = None if pb is None or pa is None else round(pa - pb, 6)
    if _PROFILE_STAGES["on"]:
        tcopy = time.perf_counter()
        raw = _own_probe_buffers(raw)
        window["copy_s"] = round(time.perf_counter() - tcopy, 6)
        window["perf_after"] = time.perf_counter()
    else:
        window["copy_s"] = 0.0
    window["fetch_s"] = round((window.get("slice_s") or 0.0) + (window.get("copy_s") or 0.0), 6)
    tdec = time.perf_counter()
    if isinstance(raw, np.ndarray):
        image = colour_to_bgr(raw, resolution, tone=False)
    elif isinstance(raw, dict):
        image = colour_to_bgr(_colour(raw), resolution, tone=False)
    else:
        return None, f"{how} returned {type(raw).__name__}", raw
    window["decode_s"] = round(time.perf_counter() - tdec, 6)
    if image is None:
        keys = ",".join(sorted(raw)) if isinstance(raw, dict) else ""
        return None, f"{how} had no colour array" + (f" keys={keys}" if keys else ""), raw
    if frame_is_unrendered(image):
        return None, f"{how} unrendered (all zeros)", raw
    return image, "", raw


_TRAIN_GT: dict[str, Any] = {}
_TRAIN_GT_FAIL: dict[str, int] = {"n": 0}


def train_gt_failures() -> int:
    """Ticks whose training-only GT decode raised (first one is logged)."""
    return int(_TRAIN_GT_FAIL["n"])


def take_train_gt() -> dict[str, Any]:
    """Training-only depth / semantic arrays from the last ``_poll_cameras``.

    Kept out of ``frames`` so nothing on the driving side ever sees them.
    """
    out = dict(_TRAIN_GT)
    _TRAIN_GT.clear()
    return out


def _fetch_camera(cid: str, cam: Any) -> dict[str, Any]:
    """One camera's picture, capture window and training-only GT (safe on a worker thread).

    Nothing global is touched here; ``_poll_cameras`` merges the results in
    camera order on the calling thread.
    """
    window: dict[str, Any] = {}
    image, reason, raw = _read_camera(cid, cam, window)
    if image is not None and _CAPTURE_BRACKET["on"]:
        from python.data.capture_stamp import frame_sig

        tsig = time.perf_counter()
        window["sig"] = frame_sig(image)  # stale_frame_qc.frame_signature: one duplicate definition
        window["sig_s"] = round(time.perf_counter() - tsig, 6)
    else:
        window["sig_s"] = 0.0
    gt: dict[str, Any] = {}
    gt_exc: BaseException | None = None
    tgt = time.perf_counter()
    if image is not None and (
        getattr(cam, "is_render_depth", False) is True or getattr(cam, "is_render_annotations", False) is True
    ):
        from python.data import raw_frames

        try:
            gt = dict(raw_frames.train_gt_from_raw(str(cid), cam, raw))
        except Exception as exc:  # noqa: BLE001 — reported by _poll_cameras
            gt_exc = exc
    window["gt_s"] = round(time.perf_counter() - tgt, 6)
    return {"image": image, "reason": reason, "raw": raw, "window": window, "gt": gt, "gt_exc": gt_exc}


def parallel_safe(cams: dict[str, Any]) -> bool:
    """True when every camera reads shared memory only (``stream_raw``, no GE request).

    BeamNGpy's ``stream_raw`` copies the camera's own shared-memory buffers and
    sends nothing; ``poll``/``poll_raw`` (socket transport) talk over the one
    BeamNGpy socket, which is not thread-safe, so those stay serial.
    """
    for cam in cams.values():
        if getattr(cam, "gvd_transport", "shmem") == "socket" or not callable(getattr(cam, "stream_raw", None)):
            return False
    return True


_FETCH_POOL: dict[str, Any] = {"pool": None, "n": 0}


def _fetch_pool(n: int) -> Any:
    from concurrent.futures import ThreadPoolExecutor

    if _FETCH_POOL["pool"] is None or _FETCH_POOL["n"] < n:
        if _FETCH_POOL["pool"] is not None:
            _FETCH_POOL["pool"].shutdown(wait=True)
        _FETCH_POOL["pool"] = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="gvd-cam-fetch")
        _FETCH_POOL["n"] = n
    return _FETCH_POOL["pool"]


# Capture bracket (python/data/capture_stamp.py): per-camera perf_counter window,
# pixel signature, and the previous read's state. "on" is a switch for the
# same-run timing comparison (probe), not a CLI flag. _CAP_PREV is per camera id.
_CAPTURE_BRACKET: dict[str, bool] = {"on": True}
_CAP_PREV: dict[str, dict[str, Any]] = {}


# --cam-fetch (set by main). Module state, so a test that swaps in its own
# ``_poll_cameras(cams)`` keeps working.
_CAM_FETCH: dict[str, bool] = {"parallel": False}

# Probe-only: restrict _attach_cameras to this set (None = all yaml cams).
_ATTACH_ONLY: dict[str, frozenset[str] | None] = {"ids": None}
# Last _poll_cameras perf_counter sub-spans (seconds), wall and per-cam sum/max.
_POLL_STAGES: dict[str, float] = {}
_PROFILE_STAGES: dict[str, bool] = {"on": False}
from python.collect.tick_marks import TickMarks  # noqa: E402  (probe only)

_MARKS = TickMarks()
_mk = _MARKS.mark


def _poll_cameras(
    cams: dict[str, Any], *, parallel: bool | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Pictures as the sensor returned them, plus why each camera was dropped.

    ``parallel`` (``--cam-fetch parallel``) reads and decodes every camera on a
    thread pool when ``parallel_safe(cams)``; it returns only after all of them
    are back, so the tick still holds one reading per camera, each with its own
    capture window. Results merge in camera order: same frames, stamps and GT
    as the serial path.
    """
    frames: dict[str, Any] = {}
    stamps: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    _TRAIN_GT.clear()
    if parallel is None:
        parallel = bool(_CAM_FETCH["parallel"])
    items = list(cams.items())
    if parallel and len(items) > 1 and parallel_safe(cams):
        pool = _fetch_pool(len(items))
        futures = [pool.submit(_fetch_camera, str(cid), cam) for cid, cam in items]
        results = [f.result() for f in futures]
    else:
        results = [_fetch_camera(str(cid), cam) for cid, cam in items]
    for (cid, cam), got in zip(items, results):
        image, reason, raw, window = got["image"], got["reason"], got["raw"], got["window"]
        if image is None:
            reasons[str(cid)] = reason or "missing"
            continue
        frames[cid] = image
        if got["gt_exc"] is not None:
            exc = got["gt_exc"]
            # Training-only GT never stops collection; colour frames still go out.
            _TRAIN_GT_FAIL["n"] += 1
            if _TRAIN_GT_FAIL["n"] == 1:
                print(
                    f"collect WARNING train_gt decode failed for {cid} "
                    f"({type(exc).__name__}: {exc}); GT skipped, colour kept "
                    "(count in train_gt_failures)",
                    flush=True,
                )
        else:
            _TRAIN_GT.update(got["gt"])
        sensor_t = None
        if isinstance(raw, dict):
            for key in ("timestamp", "time", "t"):
                if raw.get(key) is not None:
                    sensor_t = raw.get(key)
                    break
        # Capture window per frame: monotonic before and after the BeamNG
        # call, wall clock (time.time()) as its own field, and the sensor's
        # own time when BeamNG returns one. ``call_s`` is the perf_counter
        # duration of the call (a duration only, not a timestamp).
        perf0, perf1 = window.get("perf_before"), window.get("perf_after")
        stamps[cid] = {
            "wall": window.get("wall", time.time()),
            "mono_before": window.get("mono_before"),
            "mono_after": window.get("mono_after"),
            "call_s": None if perf0 is None or perf1 is None else round(perf1 - perf0, 6),
            "sensor_t": sensor_t,
        }
        if _CAPTURE_BRACKET["on"]:
            try:
                from python.data.capture_stamp import capture_bracket

                fields, keep = capture_bracket(_CAP_PREV.get(str(cid)), perf0, perf1, window.get("sig"))
                _CAP_PREV[str(cid)] = keep
                stamps[cid].update(fields)
            except Exception:  # noqa: BLE001 — a failed bracket is an unstamped frame, never a stalled tick
                _CAP_PREV.pop(str(cid), None)
    # Probe stage roll-up: max ≈ parallel wall; sum = serial work.
    _POLL_STAGES.clear()
    for key in ("fetch_s", "decode_s", "sig_s", "gt_s", "slice_s", "copy_s"):
        vals = [
            float(got["window"][key])
            for got in results
            if isinstance(got.get("window"), dict) and got["window"].get(key) is not None
        ]
        if vals:
            _POLL_STAGES[key] = round(max(vals), 6)
            _POLL_STAGES[f"{key[:-2]}_sum_s"] = round(sum(vals), 6)
    per_cam: dict[str, dict[str, float]] = {}
    for (cid, _cam), got in zip(items, results):
        window = got.get("window") if isinstance(got, dict) else None
        if not isinstance(window, dict):
            continue
        rec = {
            k: float(window[k])
            for k in ("fetch_s", "decode_s", "sig_s", "gt_s", "slice_s", "copy_s")
            if window.get(k) is not None
        }
        if rec:
            per_cam[str(cid)] = rec
    if per_cam:
        _POLL_STAGES["per_cam"] = per_cam  # type: ignore[assignment]
    return frames, stamps, reasons


def _write_collect_crash(directory: Any, message: str, reasons: dict[str, str]) -> None:
    if directory is None:
        return
    path = Path(directory) / "collect_crash.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(message.rstrip() + "\n" + json.dumps(reasons, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _send_ahead(owner: Any, msg_type: str, chunk: str | None) -> Any:
    """Write one BeamNGpy Lua request without waiting for its reply (``None`` if it cannot)."""
    send = getattr(owner, "_send", None)
    if chunk is None or not callable(send):
        return None
    try:
        return send({"type": msg_type, "chunk": chunk, "resp": True})
    except Exception:
        return None


def _reply_of(pending: Any, reply_type: str) -> Any:
    """The Lua reply of a request sent by ``_send_ahead``. Any failure is ``None``."""
    try:
        return pending.recv(reply_type).get("resp", None)
    except Exception:
        return None


def _beamngpy_version() -> Any:
    """``beamngpy.__version__``, or ``None`` when it cannot be read."""
    try:
        import beamngpy

        return getattr(beamngpy, "__version__", None)
    except Exception:
        return None


def _beamngpy_pipeline_ok(version: Any) -> bool:
    """Send-ahead is only used on BeamNGpy 1.36.x ("1.36" or "1.36.N"): the wire it was built and tested for."""
    return isinstance(version, str) and re.fullmatch(r"1\.36(?:\.\d+)?", version.strip()) is not None


def _read_vehicle_ctl(
    vehicle: Any, bng: Any, probe_chunk: str | None, traffic_chunk: str | None, *, pipelined: bool = True
) -> tuple[dict[str, Any], Any, Any]:
    """``_read_vehicle`` plus the control probe (vehicle Lua) and the traffic read (GE Lua).

    Each BeamNGpy call waits for the game to answer, and the game answers on
    its next frame, so a separate probe and traffic call each cost a frame on
    top of the sensor poll. Here both requests are written first (BeamNGpy's
    ``_send``, which does not wait), then the sensor poll waits once, and the
    game answers all three on that frame. Replies are matched by request id, so
    the probe's reply is buffered while the poll waits. Same Lua chunks, same
    replies. With ``pipelined=False`` (BeamNGpy other than 1.36.x), or when
    this BeamNGpy has no ``_send``, the calls run one after another, as before. Returns ``(sample, probe reply, traffic reply)``;
    a reply is ``None`` when not asked or when it failed.
    """
    _t0 = time.perf_counter()
    ve = _send_ahead(vehicle, "QueueLuaCommandVE", probe_chunk) if pipelined else None
    ge = _send_ahead(bng, "QueueLuaCommandGE", traffic_chunk) if pipelined else None
    _t1 = time.perf_counter()
    sample = _read_vehicle(vehicle)
    _t2 = time.perf_counter()
    probe = None
    if probe_chunk is not None:
        probe = _reply_of(ve, "ExecutedLuaChunkVE") if ve is not None else _ask_vehicle(vehicle, probe_chunk)
    _t3 = time.perf_counter()
    traffic = None
    if traffic_chunk is not None:
        if ge is not None:
            traffic = _reply_of(ge, "ExecutedLuaChunkGE")
        else:
            try:
                from python.collect.level_session import lua_call

                traffic = lua_call(bng, traffic_chunk)
            except Exception:
                traffic = None
    _t4 = time.perf_counter()
    # PROBE (--profile-stages): sub-spans of veh_poll_s; read by the tick loop.
    _VEH_SPANS.clear()
    _VEH_SPANS.update(
        send_s=_t1 - _t0, ego_read_s=_t2 - _t1, probe_reply_s=_t3 - _t2,
        traffic_read_s=(_t4 - _t3) if traffic_chunk is not None else 0.0,
    )
    return sample, probe, traffic


_VEH_SPANS: dict[str, float] = {}


def _settled_xyz(vehicle: Any) -> tuple[float, float, float] | None:
    """The vehicle's pose after a teleport settle poll, or None if it cannot be read."""
    sample = _read_vehicle(vehicle)
    pos = sample.get("pos") if isinstance(sample, dict) else None
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        try:
            return (float(pos[0]), float(pos[1]), float(pos[2]))
        except (TypeError, ValueError):
            return None
    return None


def _read_vehicle(vehicle: Any) -> dict[str, Any]:
    """One sensor poll. Controls are whatever the vehicle state actually holds."""
    try:
        if hasattr(vehicle, "poll_sensors"):
            vehicle.poll_sensors()
    except Exception:
        pass
    state = getattr(vehicle, "state", None)
    if not isinstance(state, dict):
        try:
            state = vehicle.sensors.poll() if hasattr(vehicle, "sensors") else None
        except Exception:
            state = None
    state = dict(state) if isinstance(state, dict) else None
    try:
        sensors = getattr(vehicle, "sensors", None)
        el = sensors["electrics"] if sensors is not None else None
        data = getattr(el, "data", el)
        if state is not None and data is not None:
            state["electrics"] = {str(k): data[k] for k in data}
    except Exception:
        pass
    try:
        sensors = getattr(vehicle, "sensors", None)
        dmg = sensors["damage"] if sensors is not None else None
        dmg_data = getattr(dmg, "data", dmg)
        if state is not None and state.get("damage") is None and dmg_data is not None:
            total = dmg_data.get("damage")
            if total is not None:
                state["damage"] = float(total)
    except Exception:
        pass
    sample = controls_from_state(state)
    sample.update(control_log.vehicle_fields(state))
    up = state.get("up") if isinstance(state, dict) else None
    if isinstance(up, (list, tuple)) and len(up) >= 3:
        try:
            sample["up"] = [float(up[0]), float(up[1]), float(up[2])]
        except (TypeError, ValueError):
            pass
    if sample.get("pos") is None and isinstance(state, dict):
        pos = state.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            sample["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
    # BeamNGpy's State sensor carries the vehicle's sim clock (obj:getSimTime()).
    # Logged per tick next to wall time; None when this BeamNG does not send it.
    sim_t = state.get("time") if isinstance(state, dict) else None
    try:
        sample["sim_t"] = None if sim_t is None else float(sim_t)
    except (TypeError, ValueError):
        sample["sim_t"] = None
    return sample


if __name__ == "__main__":
    raise SystemExit(main())
