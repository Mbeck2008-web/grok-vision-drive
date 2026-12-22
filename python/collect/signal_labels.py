"""Train-only sign and lamp labels from beamngpy traffic_signals.

Nothing here is drawn or sent to the planner. Missing APIs and unknown
lamps stay masked; they are never filled in.
"""
from __future__ import annotations

import math
import re
from typing import Any

SIGN_CLASSES = ("stop_sign", "yield", "traffic_light", "speed_limit")
LAMP_STATES = ("unknown", "red", "yellow", "green")

_CLASS_ALIASES = {
    "stop": "stop_sign",
    "stop_sign": "stop_sign",
    "yield": "yield",
    "yield_sign": "yield",
    "light": "traffic_light",
    "trafficlight": "traffic_light",
    "traffic_light": "traffic_light",
    "speed": "speed_limit",
    "speed_sign": "speed_limit",
    "speed_limit": "speed_limit",
}
_LAMP_ALIASES = {
    "unknown": "unknown",
    "red": "red",
    "yellow": "yellow",
    "amber": "yellow",
    "green": "green",
    "r": "red",
    "y": "yellow",
    "g": "green",
    # BeamNG get_map_node_signals state names (clip000: red/green/yellowTrafficLight, basicStop)
    "redtrafficlight": "red",
    "yellowtrafficlight": "yellow",
    "greentrafficlight": "green",
}


def _norm_cls(raw: Any) -> str | None:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    direct = _CLASS_ALIASES.get(key)
    if direct is not None:
        return direct
    # Instance names like "trafficLight 1", "trafficLight1", "stop 2".
    stripped = re.sub(r"[\s_]*\d+$", "", key).strip("_")
    return _CLASS_ALIASES.get(stripped)


def _norm_lamp(raw: Any, *, cls: str) -> str:
    if cls != "traffic_light":
        return "unknown"
    key = str(raw or "").strip().lower()
    return _LAMP_ALIASES.get(key, "unknown")


def read_map_node_signals(bng: Any) -> tuple[Any, str | None]:
    """Call ``traffic_signals.get_map_node_signals`` if it exists."""
    api = getattr(bng, "traffic_signals", None)
    if api is None:
        return None, "missing traffic_signals"
    fn = getattr(api, "get_map_node_signals", None)
    if fn is None or not callable(fn):
        return None, "missing get_map_node_signals"
    try:
        return fn(), None
    except Exception as exc:  # noqa: BLE001 — a live dump must not invent labels
        return None, f"get_map_node_signals failed: {exc}"


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        if value.get("x") is None or value.get("y") is None:
            return None
        return float(value["x"]), float(value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None:
        return float(value[0]), float(value[1])
    return None


def world_to_ego(
    world_xy: tuple[float, float],
    ego_pos: Any,
    ego_dir: Any,
) -> tuple[float, float] | None:
    """Vehicle frame: x right, y forward. Same basis as painted_lanes."""
    pos = _xy(ego_pos)
    direction = _xy(ego_dir)
    if pos is None or direction is None:
        return None
    fx, fy = direction
    norm = math.hypot(fx, fy)
    if norm < 1e-6:
        return None
    fx, fy = fx / norm, fy / norm
    rx, ry = fy, -fx
    dx, dy = world_xy[0] - pos[0], world_xy[1] - pos[1]
    x, y = dx * rx + dy * ry, dx * fx + dy * fy
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _looks_like_entry(item: Any) -> bool:
    return isinstance(item, dict) and any(
        key in item
        for key in ("instance", "name", "cls", "class", "type", "pos", "position", "state", "action")
    )


def _recognized_item(item: Any) -> bool:
    if _looks_like_entry(item):
        return True
    if isinstance(item, dict):
        return all(_recognized_item(value) for value in item.values())
    if isinstance(item, (list, tuple)):
        return all(_recognized_item(value) for value in item)
    return False


def recognized_payload(raw: Any) -> bool:
    """True for an empty or documented traffic_signals dump, else False."""
    if raw is None:
        return True
    if isinstance(raw, (list, tuple)):
        return len(raw) == 0 or all(_recognized_item(item) for item in raw)
    if isinstance(raw, dict):
        return len(raw) == 0 or _recognized_item(raw)
    return False


def _as_signal_list(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        if any(k in raw for k in ("pos", "position", "cls", "name", "type")):
            return [raw]
        out: list[Any] = []
        for value in raw.values():
            out.extend(_as_signal_list(value))
        return out
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            out.extend(_as_signal_list(item))
        return out
    return []


def _signal_entries(raw: Any, path: tuple[str, ...] = ()) -> list[tuple[Any, str | None]]:
    """``_as_signal_list`` that keeps each entry's approach.

    ``get_map_node_signals`` nests entries as ``{from_node: {to_node: [entry, ...]}}``: the pair is
    the approach the signal controls (clip000: ``DR94_2>wpTown_6``). Any other shape has no approach
    (``None``); it is never guessed.
    """
    if raw is None:
        return []
    if isinstance(raw, dict):
        if any(k in raw for k in ("pos", "position", "cls", "name", "type")):
            return [(raw, ">".join(path) if len(path) == 2 else None)]
        out: list[tuple[Any, str | None]] = []
        for key, value in raw.items():
            out.extend(_signal_entries(value, path + (str(key),)))
        return out
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            out.extend(_signal_entries(item, path))
        return out
    return []


def _z(value: Any) -> float | None:
    if isinstance(value, dict):
        z = value.get("z")
    elif isinstance(value, (list, tuple)) and len(value) >= 3:
        z = value[2]
    else:
        z = None
    try:
        return None if z is None else float(z)
    except (TypeError, ValueError):
        return None


def sign_id(cls: str, world_xy: tuple[float, float]) -> str:
    """``<cls>@<x>,<y>`` from the world position (0.1 m grid): the same sign has the same id on every tick."""
    # ``+ 0.0`` turns a rounded -0.0 into 0.0: -0.04 and 0.04 are the same place, so the same id
    return f"{cls}@{round(float(world_xy[0]), 1) + 0.0:.1f},{round(float(world_xy[1]), 1) + 0.0:.1f}"


POS_KIND_STOP_POINT = "stop_point"
POS_KIND_SIGN_OBJECT = "sign_object"


def labels_from_signals(raw: Any, ego_pos: Any, ego_dir: Any) -> list[dict[str, Any]]:
    """Ego-frame signs. Unknown class or pose is dropped, not guessed."""
    out: list[dict[str, Any]] = []
    ego_z = _z(ego_pos)
    for item, approach in _signal_entries(raw):
        if not isinstance(item, dict):
            continue
        cls = _norm_cls(
            item.get("cls")
            or item.get("class")
            or item.get("instance")
            or item.get("name")
            or item.get("type")
        )
        if cls is None or cls not in SIGN_CLASSES:
            continue
        raw_pos = item.get("pos") or item.get("position") or item.get("xyz")
        pos = _xy(raw_pos)
        if pos is None:
            continue
        z = _z(raw_pos)
        ego = world_to_ego(pos, ego_pos, ego_dir)
        if ego is None:
            continue
        out.append(
            {
                # Stable across ticks: the world position, not the ego-frame one. Stage 2b scores one event
                # per id (python/train/stop_events.py); a sign without an id cannot be tracked.
                "id": sign_id(cls, pos),
                "cls": cls,
                "x": float(ego[0]),
                "y": float(ego[1]),
                "state": _norm_lamp(item.get("state") or item.get("lamp") or item.get("signal"), cls=cls),
                "src": "traffic_signals",
                # What x/y IS: BeamNG's stop point for the approach (where the car stops), never the sign
                # face or lamp head (gvd-audits/pass3 P3-09/P3-10 compared it to heads 4.8-10.9 m away).
                # The map payload carries no head/face position (keys action/instance/pos/state).
                "pos_kind": POS_KIND_STOP_POINT,
                # The approach this signal controls (from>to map nodes); None when the dump has no nesting.
                # ``pos`` is BeamNG's stop point for that approach, not the lamp head: on clip000 the
                # rendered heads sit 9-15 m past it (gvd-audits/pr297 issue05). Use ``approach`` /
                # ``ego_approach`` to pick the ego's lamp, not lateral distance to ``pos``.
                "approach": approach,
                # World height and height relative to the car (None when either is missing).
                "z": z,
                "dz": None if z is None or ego_z is None else z - ego_z,
            }
        )
    out.sort(key=lambda row: (row["y"], row["x"], row["cls"]))
    return out


# Signs and lamps more than this far behind the car are dropped. Its own constant, not an alias of
# stop_events.LINE_TOL_M: the invariant is SIGN_BEHIND_M >= LINE_TOL_M (stage 2b keeps tracking a
# target until y < -LINE_TOL_M, so the sign must outlive that window). test_signal_labels pins the
# inequality, so tightening LINE_TOL_M never changes which signs count as behind; loosening it past
# 1.0 m fails the test instead of silently cutting stop events short.
SIGN_BEHIND_M = 1.0


# A signal is on the ego's approach when the car's own later track passes within this distance of its
# stop point. clip000 (logs p297_approach_trace.txt): the ego's own heads/stops pass at 1.37-1.68 m,
# the opposing / cross approaches at >= 5.6 m. Half a 3.5 m lane plus margin.
APPROACH_TOL_M = 2.0


def _track_distance(point: tuple[float, float], track: list[tuple[float, float]]) -> float | None:
    """Shortest distance from ``point`` to the polyline ``track``; None for an empty track."""
    if not track:
        return None
    if len(track) == 1:
        return math.hypot(point[0] - track[0][0], point[1] - track[0][1])
    best = math.inf
    for (ax, ay), (bx, by) in zip(track[:-1], track[1:]):
        dx, dy = bx - ax, by - ay
        den = dx * dx + dy * dy
        t = 0.0 if den < 1e-12 else max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / den))
        best = min(best, math.hypot(point[0] - (ax + t * dx), point[1] - (ay + t * dy)))
    return best


def _track_length(track: list[tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(track[:-1], track[1:]))


def on_ego_track(
    point: tuple[float, float], track: list[tuple[float, float]], reach_m: float, tol_m: float,
) -> bool | None:
    """Hindsight: does the car's own later ``track`` pass within ``tol_m`` of ``point``?

    None when the recording ends before the car could have reached it (remaining track shorter than
    ``reach_m``, the distance to the point) and it was not passed: unknown, never guessed.
    """
    if not (math.isfinite(point[0]) and math.isfinite(point[1]) and math.isfinite(reach_m)):
        return None  # a NaN/inf target is unknown, never a definite False (Breaker I6)
    d = _track_distance(point, track)
    if d is None:
        return None
    if d <= tol_m:
        return True
    if _track_length(track) < reach_m:
        return None
    return False


# A step between consecutive poses longer than this is a respawn, teleport or clock jump, not driving
# (40 m/s at the 0.3 s worst tick is 12 m). The hindsight track stops there: the chord across a jump
# was never driven (Breaker I7/I21).
TRACK_JUMP_M = 15.0


def future_track(track: list[Any], k: int) -> list[tuple[float, float]]:
    """The car's track from row ``k`` on: rows without a pose skipped (their slots keep the index), cut
    at the first jump longer than ``TRACK_JUMP_M``. Never includes rows before ``k``."""
    out: list[tuple[float, float]] = []
    for p in track[k:]:
        if p is None or not (math.isfinite(p[0]) and math.isfinite(p[1])):
            continue
        if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > TRACK_JUMP_M:
            break
        out.append((float(p[0]), float(p[1])))
    return out


def _ego_to_world(x: float, y: float, pos: Any, direction: Any) -> tuple[float, float] | None:
    p, d = _xy(pos), _xy(direction)
    if p is None or d is None:
        return None
    n = math.hypot(d[0], d[1])
    if n < 1e-6:
        return None
    fx, fy = d[0] / n, d[1] / n
    wx, wy = p[0] + x * fy + y * fx, p[1] - x * fx + y * fy
    return (wx, wy) if math.isfinite(wx) and math.isfinite(wy) else None


def flag_ego_approach(
    sign_rows: list[dict[str, Any]],
    state_rows: list[dict[str, Any]],
    tol_m: float = APPROACH_TOL_M,
    *,
    pose_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Set ``ego_approach`` on every sign: True / False / None (see ``on_ego_track``), from hindsight.

    Rows are aligned by index with ``state_rows`` (the export writes one sign row per state row).
    ``pose_rows`` (default ``state_rows``) is the pose each sign row was placed at; the track is always
    the recorded ``state_rows``.
    Offline train/eval only: it reads the car's future poses, which the live path never has.
    """
    track: list[tuple[float, float]] = []
    for state in state_rows:
        pose = ego_pose(state)
        xy = _xy(pose[0]) if pose is not None else None
        track.append(xy if xy is not None else (math.nan, math.nan))
    out: list[dict[str, Any]] = []
    for k, row in enumerate(sign_rows):
        at = state_rows if pose_rows is None else pose_rows  # the pose the signs were placed at
        state = at[k] if k < len(at) else None
        pose = ego_pose(state)
        if not isinstance(row, dict) or not isinstance(row.get("signs"), list) or pose is None:
            out.append(row)
            continue
        future = future_track(track, k)
        signs = []
        for sign in row["signs"]:
            sign = dict(sign)
            try:
                sx, sy = float(sign["x"]), float(sign["y"])
            except (KeyError, TypeError, ValueError):
                sx, sy = math.nan, math.nan
            world = _ego_to_world(sx, sy, pose[0], pose[1])
            reach = math.hypot(sx, sy)
            sign["ego_approach"] = None if world is None else on_ego_track(world, future, reach, tol_m)
            signs.append(sign)
        row = dict(row)
        row["signs"] = signs
        out.append(row)
    return out


def ego_pose(row: Any) -> tuple[Any, Any] | None:
    """``(pos, dir)`` of the car in one ``state.jsonl`` row, or None.

    The recorder keeps the pose under ``row["ego"]`` (``pos``, ``dir``). Older and synthetic rows
    carry it at the top level; those still read.
    """
    if not isinstance(row, dict):
        return None
    ego = row.get("ego")
    src = ego if isinstance(ego, dict) and ego.get("pos") is not None else row
    pos = src.get("pos")
    direction = src.get("dir") if src.get("dir") is not None else src.get("direction")
    if not _finite_vec(pos) or not _finite_vec(direction):
        return None  # a NaN/inf pose is no pose (Breaker I2): the row is skipped, never labelled
    return pos, direction


def _finite_vec(value: Any) -> bool:
    """x and y (and z when given) present and finite."""
    if _xy(value) is None:
        return False
    if isinstance(value, dict):
        comps = [value.get("x"), value.get("y")] + ([value["z"]] if value.get("z") is not None else [])
    else:
        comps = [v for v in list(value)[:3] if v is not None] if len(value) > 2 else list(value)[:2]
    try:
        return all(math.isfinite(float(v)) for v in comps)
    except (TypeError, ValueError):
        return False


def sidecar_row(
    *,
    t: Any,
    raw: Any,
    err: str | None,
    ego_pos: Any,
    ego_dir: Any,
) -> dict[str, Any]:
    if err:
        return {"err": str(err), "t": t}
    if not recognized_payload(raw):
        return {"err": "unrecognized traffic_signals payload", "t": t}
    signs = [row for row in labels_from_signals(raw, ego_pos, ego_dir) if row["y"] >= -SIGN_BEHIND_M]
    return {"t": t, "signs": signs}


def _tkey(stamp: Any) -> str:
    try:
        return f"{float(stamp):.4f}"
    except (TypeError, ValueError):
        return str(stamp)


def signal_payload(row: Any) -> tuple[Any, str | None]:
    """Split one ``signals.jsonl`` object into ``(raw, err)``.

    ``{t, err}`` is a missing API. ``{t, signals: payload}`` (or ``raw``) is a
    real dump. A row with neither is missing, not an empty network.
    """
    if not isinstance(row, dict):
        return None, "unrecognized traffic_signals payload"
    err = row.get("err")
    if err:
        return None, str(err)
    if "signals" in row:
        return row.get("signals"), None
    if "raw" in row:
        return row.get("raw"), None
    extra = {key: value for key, value in row.items() if key != "t"}
    if not extra:
        return None, "missing signals"
    return extra, None


def signs_for_state(state_row: Any, signal_row: Any) -> dict[str, Any]:
    """One ``signs.jsonl`` object. Missing data is an ``err`` row, never a lamp."""
    t = state_row.get("t") if isinstance(state_row, dict) else None
    if signal_row is None:
        return {"err": "missing signals", "t": t}
    raw, err = signal_payload(signal_row)
    if err:
        return {"err": err, "t": t}
    pose = ego_pose(state_row)
    if pose is None:
        return {"err": "missing ego pose", "t": t}
    return sidecar_row(t=t, raw=raw, err=None, ego_pos=pose[0], ego_dir=pose[1])


def label_signs(state_rows: Any, signal_rows: Any) -> list[dict[str, Any]]:
    """Join per-tick ``signals.jsonl`` onto ``state.jsonl`` by ``t``.

    The first signal row for a timestamp wins. A state row with no partner
    is masked. This does not stamp one dump onto every tick.
    """
    index: dict[str, Any] = {}
    for row in signal_rows or []:
        if isinstance(row, dict) and "t" in row:
            index.setdefault(_tkey(row.get("t")), row)
    out: list[dict[str, Any]] = []
    for state in state_rows or []:
        key = _tkey(state.get("t") if isinstance(state, dict) else None)
        out.append(signs_for_state(state, index.get(key)))
    return out
